"""The digital twin's stages on the plane (``degrade/twin.rs``) against the live Python twin.

Every torch RNG call the twin makes is recorded in call order and injected into the native chain
under ``<stage>.<name>``: the stage's own draws, then the receiver noise's SNR uniform and its
per-sample normal pair, then the undersampling permutation. Bound per stage: the op's own bound
(``FFT_RTOL``; ``4 FFT_RTOL`` for b0_distortion, the EPI exception of ``B0_GEOMETRIC_RTOL``) plus
one ``FFT_RTOL`` for the twin's k-space FFT pair the chain does not share; a chain adds its stages'.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
torch = pytest.importorskip("torch")

from spectramr.data.transforms.sim2rank_sources import SOURCES  # noqa: E402
from spectramr.infrastructure.physics.degradations.geometry import (  # noqa: E402
    AcquisitionGeometry,
    AcquisitionMode,
)

FFT_RTOL = 1e-6
OP_BOUND = {"b0_distortion": 4}
PORTED = (
    "b0", "b0_distortion", "b1", "chemical_shift", "eddy_current", "gibbs",
    "gradient_nonlinearity", "magic_angle", "motion", "noise", "rf_crosstalk", "rf_zipper",
    "spike_noise", "undersampling",
)  # fmt: skip
GEOM = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)
MASTER = 4321
SHAPE = (2, 2, 16, 12)


def make_x(shape=SHAPE, seed=0):
    g = torch.Generator().manual_seed(seed)
    h, w = shape[-2:]
    env = torch.exp(-2.0 * (torch.linspace(-1, 1, h)[:, None] ** 2 + torch.linspace(-1, 1, w) ** 2))
    re, im = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    return (torch.complex(re, im) * env + 2.0 * env).to(torch.complex64)


@contextlib.contextmanager
def recording():
    """Log ``(kind, values)`` of every torch.rand / randn / randperm / Tensor.normal_ call."""
    log, real = [], (torch.rand, torch.randn, torch.randperm, torch.Tensor.normal_)

    def wrap(kind, fn):
        def call(*a, **k):
            out = fn(*a, **k)
            log.append((kind, out.detach().reshape(-1).to(torch.float32).clone()))
            return out

        return call

    torch.rand, torch.randn, torch.randperm = (
        wrap(k, f) for k, f in zip(("rand", "randn", "perm"), real[:3], strict=True)
    )
    torch.Tensor.normal_ = wrap("normal", real[3])
    try:
        yield log
    finally:
        torch.rand, torch.randn, torch.randperm, torch.Tensor.normal_ = real


def draws_of(log, b, stage_counts, undersampled):
    """The recorded draws named for the native chain; ``stage_counts`` in the twin's order."""
    tail = 1 + 2 * b + (1 if undersampled else 0)
    head, noise = log[: len(log) - tail], log[len(log) - tail :]
    flat = torch.cat([v for _, v in head]) if head else torch.zeros(0)
    out, at = {}, 0
    for i, (name, count) in enumerate(stage_counts):
        n = len(flat) - at if count is None or i == len(stage_counts) - 1 else count
        out[name], at = flat[at : at + n].numpy(), at + n
    assert at == len(flat), "a stage's draws were not all assigned"
    out["noise.u"] = noise[0][1].numpy()
    pairs = [v for _, v in noise[1 : 1 + 2 * b]]
    out["noise.re"] = torch.cat(pairs[0::2]).numpy()
    out["noise.im"] = torch.cat(pairs[1::2]).numpy()
    if undersampled:
        out["undersampling.perm"] = noise[-1][1].numpy()
    return out


STAGE_DRAW = {
    "motion": "motion.rand", "b0_distortion": "b0_distortion.randn",
    "gradient_nonlinearity": "gradient_nonlinearity.randn", "magic_angle": "magic_angle.rand",
    "b0": "b0.randn", "eddy_current": "eddy_current.randn", "spike_noise": "spike_noise.rand",
    "b1": "b1.rand", "rf_zipper": "rf_zipper.rows",
}  # fmt: skip


def relmax(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def native_run(axis, x, theta, draws, chain=None, master=MASTER):
    out = np.empty_like(x)
    native.degrade_into("twin_native", axis, x, out, theta, master, draws=draws, chain=chain)
    return out


@pytest.mark.parametrize("axis", PORTED)
@pytest.mark.parametrize("theta", [0.0, 0.37, 1.0])
def test_one_stage_matches_the_python_twin_given_its_draws(axis, theta):
    x = make_x()
    bound = SOURCES["twin_native"].bind(axis, {}, {})
    with recording() as log:
        want = bound.run(x, theta, MASTER, geometry=GEOM, inputs={}).numpy()
    counts = [(STAGE_DRAW[axis], None)] if axis in STAGE_DRAW else []
    draws = draws_of(log, SHAPE[0], counts, axis == "undersampling" and theta > 0)
    got = native_run(axis, x.numpy(), theta, draws)
    assert relmax(got, want) <= (OP_BOUND.get(axis, 1) + 1) * FFT_RTOL


CHAIN = (
    "motion", "b1", "b0", "eddy_current", "spike_noise", "rf_zipper", "noise", "undersampling",
    "rf_crosstalk",
)  # fmt: skip


@pytest.mark.parametrize("theta", [0.37, 1.0])
def test_a_chain_matches_a_python_twin_with_those_stages_on(theta):
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    b, _, h, w = SHAPE
    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in CHAIN if s in _NATIVE_STAGE_FLAGS})
    twin = DigitalTwinSimulator(
        im_size=(h, w), marker_type="none", progressive_degradations=list(CHAIN),
        degradation_ranges=dict.fromkeys(CHAIN, (0.0, 1.0)), mask_axis="phase",
        phase_encode_axis=-2, **flags,
    )  # fmt: skip
    x = make_x()
    with recording() as log:
        want = twin(x, corruption_factor=theta, degradation_only=True, seed=99)[0].numpy()
    p = min(8, h)
    c = SHAPE[1]
    counts = [
        ("motion.rand", b * (2 * h + p)), ("b1.rand", 4 * b), ("b0.randn", 6 * b),
        ("eddy_current.randn", 2 * b), ("spike_noise.rand", b * (h * w + 2 * c * h * w)),
        ("rf_zipper.rows", None),
    ]  # fmt: skip
    draws = draws_of(log, b, counts, True)
    got = native_run("motion", x.numpy(), theta, draws, chain=list(CHAIN[1:]))
    assert relmax(got, want) <= (len(CHAIN) + 1) * FFT_RTOL


def kspace(y):
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def mask_of(y):
    return (np.abs(kspace(y)).mean(axis=(1, 3)) > 1e-3).astype(int)


def test_native_masks_follow_the_twin_rule_and_cover_the_outer_lines_evenly():
    h, w = 20, 8
    x = np.fft.fftshift(np.fft.ifft2(np.ones((1, 1, h, w)), norm="ortho")).astype(np.complex64)
    freq = np.zeros(h)
    for seed in range(300):
        m = mask_of(native_run("undersampling", x, 1.0, None, master=seed))[0]
        assert m.sum() == 5 and m[10] == 1  # round(20 / 4) lines; int(20 * 0.08) = 1 ACS line
        freq += m
    outer = np.delete(freq, 10) / 300
    assert np.abs(outer - 4 / 19).max() < 5 * np.sqrt(4 / 19 / 300)


def test_the_mask_depends_on_the_slice_count_as_the_twin_s_does():
    x = make_x((3, 1, 16, 12)).numpy()
    differ = sum(
        not np.array_equal(mask_of(native_run("undersampling", x[:1], 1.0, None, master=s))[0],
                           mask_of(native_run("undersampling", x, 1.0, None, master=s))[0])
        for s in range(20)
    )  # fmt: skip
    assert differ > 0


def test_a_draw_outside_a_scope_raises_and_injected_draws_need_no_scope():
    x = make_x().numpy()
    with pytest.raises(ValueError, match="outside a draw scope"):
        native_run("gibbs", x, 0.5, None, master=None)
    b, n = SHAPE[0], int(np.prod(SHAPE[1:]))
    draws = {"noise.u": np.zeros(1, np.float32), "noise.re": np.zeros(b * n, np.float32),
             "noise.im": np.zeros(b * n, np.float32)}  # fmt: skip
    assert np.isfinite(native_run("gibbs", x, 0.5, draws, master=None)).all()
    with pytest.raises(ValueError, match="needs a master seed"):
        native.degrade_into("physics_registry", "gibbs", x, np.empty_like(x), 0.5, None)


@pytest.mark.parametrize(
    "opts, err, match",
    [
        ({"bogus": 1.0}, TypeError, "unexpected keyword argument .bogus."),
        ({"motion_type": "periodic"}, ValueError, "motion_type='periodic' is not ported"),
        ({"im_size": 4}, ValueError, "may not set"),
        ({"enable_b0": True}, ValueError, "may not set"),
        ({"snr_range": (1.0, 2.0)}, TypeError, "option .snr_range."),
    ],
)
def test_twin_kwargs_are_refused_by_name(opts, err, match):
    x = make_x().numpy()
    with pytest.raises(err, match=match):
        native.degrade_into("twin_native", "motion", x, np.empty_like(x), 0.5, 1, options=opts)


def test_bad_chains_raise():
    x = make_x().numpy()
    with pytest.raises(ValueError, match="given twice"):
        native_run("b0", x, 0.5, None, chain=["b0"])
    with pytest.raises(ValueError, match="no chain"):
        native.degrade_into("physics_registry", "gibbs", x, np.empty_like(x), 0.5, 1, chain=["b0"])
