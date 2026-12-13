"""Contract, planted-violation and Python-comparison tests of the Rust Poisson-disc masks.

The Rust generator is Philox, not torch, so masks never match Python bit for bit: the q-map
is the one bitwise parity; everything else is a property or a statistic.
"""

import math

import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

SLOPE = 3.0
H, W = 48, 40


def q_map(h: int, w: int, radius: float, slope: float = SLOPE) -> np.ndarray:
    """The ``quantised`` array of ``variable_density_poisson_disc``, restated independently."""
    ky = (torch.arange(h, dtype=torch.float64) - h // 2) / (h / 2)
    kx = (torch.arange(w, dtype=torch.float64) - w // 2) / (w / 2)
    rho = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).clamp(max=1.0)
    return torch.round(4.0 * radius * (1.0 + slope * rho)).numpy().astype(np.int64)


def check_distance_rule(kept: np.ndarray, q: np.ndarray) -> None:
    """No kept pair closer than ``min(q_i, q_j) / 4`` (the order-free form of the rule)."""
    reach = max(0, math.ceil(int(q.max()) / 4) - 1)
    h, w = kept.shape
    for dy in range(reach + 1):
        for dx in range(-reach, reach + 1):
            if (dy, dx) <= (0, 0):
                continue
            ya, yb = slice(0, h - dy), slice(dy, h)
            xa, xb = slice(max(0, -dx), w - max(0, dx)), slice(max(0, dx), w + min(0, dx))
            both = kept[ya, xa] & kept[yb, xb]
            limit = np.minimum(q[ya, xa], q[yb, xb])
            bad = both & (16 * (dy * dy + dx * dx) < limit * limit)
            assert not bad.any(), f"distance rule violated at offset ({dy}, {dx})"


def check_mask(mask, support, calib, count, radius, *, distance=True) -> None:
    """The ``_draw_poisson`` contract for one ``(H, W)`` mask; raises AssertionError."""
    assert mask.dtype == np.bool_ and mask.shape == support.shape, "wrong dtype or shape"
    assert not (mask & ~support).any(), "mask leaves the support"
    assert (mask | ~calib).all(), "centre region not fully sampled"
    assert int(mask.sum()) == count, f"{int(mask.sum())} bins, expected {count}"
    if distance:
        check_distance_rule(mask & ~calib, q_map(*mask.shape, radius))


def grids(h=H, w=W, edge=4, centre=8):
    support = np.zeros((h, w), dtype=bool)
    support[:, edge : w - edge] = True
    calib = np.zeros((h, w), dtype=bool)
    calib[
        h // 2 - centre // 2 : h // 2 + centre // 2, w // 2 - centre // 2 : w // 2 + centre // 2
    ] = True
    return support, calib


def draw(count, radius, batch=16, seed=3, first_index=0):
    support, calib = grids()
    return native.masks.poisson_masks(support, calib, count, radius, batch, seed, first_index)


COUNT = int(grids()[0].sum()) // 4  # R = 4 on the support
# The bisected radius: a few samples (about 5%) saturate short and are topped up.
RADIUS = native.masks.poisson_radius(grids()[0] & ~grids()[1], COUNT - int(grids()[1].sum()))


@pytest.mark.parametrize("radius", [0.0, 0.375, 1.1, 2.5, 21.0625])
@pytest.mark.parametrize("shape", [(48, 40), (33, 17), (1, 7)])
def test_q_map_is_bitwise_the_python_one(shape, radius):
    got = native.masks.poisson_quantised_radius(*shape, radius)
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, q_map(*shape, radius))


def test_saturated_sets_obey_the_contract():
    support, _ = grids()
    kept = native.masks.poisson_disc(support, 1.4, 8, seed=1)
    assert kept.shape == (8, H, W) and kept.dtype == np.bool_
    for k in kept:
        assert not (k & ~support).any()
        check_distance_rule(k, q_map(H, W, 1.4))


def test_masks_obey_the_contract():
    support, calib = grids()
    masks, topups = draw(COUNT, RADIUS)
    assert masks.shape == (16, H, W) and topups.shape == (16,) and topups.dtype == np.uint32
    for m, t in zip(masks, topups, strict=True):
        check_mask(m, support, calib, COUNT, RADIUS, distance=t == 0)
        assert support.sum() / m.sum() == pytest.approx(4.0, rel=0.01)
    assert (topups == 0).any(), "no sample exercised the distance check"


def test_equal_seeds_repeat_and_different_seeds_differ():
    a, _ = draw(COUNT, RADIUS, seed=5)
    np.testing.assert_array_equal(a, draw(COUNT, RADIUS, seed=5)[0])
    assert not np.array_equal(a, draw(COUNT, RADIUS, seed=6)[0])
    assert not np.array_equal(a[0], a[1])


def test_first_index_addresses_samples_independently_of_the_batch():
    whole, _ = draw(COUNT, RADIUS, batch=8)
    tail, _ = draw(COUNT, RADIUS, batch=3, first_index=5)
    np.testing.assert_array_equal(whole[5:], tail)


def test_into_fills_the_callers_buffer_without_copying():
    support, calib = grids()
    buf = torch.zeros(4, H, W, dtype=torch.bool)
    ptr = buf.data_ptr()
    topups = native.masks.poisson_masks_into(support, calib, COUNT, RADIUS, buf.numpy(), 9)
    assert buf.data_ptr() == ptr and topups.shape == (4,)
    np.testing.assert_array_equal(buf.numpy(), draw(COUNT, RADIUS, batch=4, seed=9)[0])
    out = np.zeros((2, H, W), dtype=bool)
    native.masks.poisson_disc_into(support, 1.4, out, 1)
    np.testing.assert_array_equal(out, native.masks.poisson_disc(support, 1.4, 2, 1))


def test_bisected_radius_saturates_to_the_need():
    support, _ = grids()
    radius = native.masks.poisson_radius(support, 200)
    assert 0 < radius < max(H, W)
    assert native.masks.poisson_disc(support, radius, 64, seed=0).sum(axis=(1, 2)).mean() >= 0.9 * 200


@pytest.mark.parametrize(
    ("call", "exc"),
    [
        (lambda s, c: native.masks.poisson_masks(s, c, int(c.sum()), 1.0, 1, 0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s, c, int(s.sum()) + 1, 1.0, 1, 0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s, c, 300, float("nan"), 1, 0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s, c, 300, -1.0, 1, 0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s, c, 300, 1.0, 1, 0, density_slope=-1.0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s, c | ~s, 300, 1.0, 1, 0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s, c[:, :-1].copy(), 300, 1.0, 1, 0), ValueError),
        (lambda s, c: native.masks.poisson_masks(s.astype(np.uint8), c, 300, 1.0, 1, 0), TypeError),
        (lambda s, c: native.masks.poisson_masks(s[None], c, 300, 1.0, 1, 0), TypeError),
        (lambda s, c: native.masks.poisson_masks(s, c, 300, 1.0, 1, -1), OverflowError),
        (
            lambda s, c: native.masks.poisson_masks(s, c, 300, 1.0, 2, 0, first_index=2**64 - 1),
            ValueError,
        ),
        (
            lambda s, c: native.masks.poisson_disc_into(s, 1.0, np.zeros((2, H, W + 1), bool), 0),
            ValueError,
        ),
        (
            lambda s, c: native.masks.poisson_disc_into(
                s, 1.0, np.zeros((2, H, 2 * W), bool)[..., ::2], 0
            ),
            ValueError,
        ),
        (lambda s, c: native.masks.poisson_radius(s, int(s.sum()) + 1), ValueError),
        (lambda s, c: native.masks.poisson_disc(np.zeros((0, 4), bool), 1.0, 1, 0), ValueError),
    ],
)
def test_invalid_arguments_raise(call, exc):
    with pytest.raises(exc):
        call(*grids())


# Planted violations: the checker above must turn red on each shape of broken mask.
def _good_mask():
    support, calib = grids()
    masks, topups = draw(COUNT, RADIUS, batch=16)
    i = int(np.flatnonzero(topups == 0)[0])
    check_mask(masks[i], support, calib, COUNT, RADIUS)  # the unplanted mask passes
    return masks[i].copy(), support, calib


def test_planted_unsampled_centre_fails():
    mask, support, calib = _good_mask()
    mask[H // 2, W // 2] = False
    with pytest.raises(AssertionError, match="centre"):
        check_mask(mask, support, calib, int(mask.sum()), RADIUS)


def test_planted_distance_violation_fails():
    mask, support, calib = _good_mask()
    ys, xs = np.nonzero(mask & ~calib)
    y, x = int(ys[0]), int(xs[0])
    mask[y, x + 1 if x + 1 < W - 4 else x - 1] = True
    with pytest.raises(AssertionError, match="distance"):
        check_mask(mask, support, calib, int(mask.sum()), RADIUS)


@pytest.mark.parametrize("delta", [-1, 1])
def test_planted_wrong_acceleration_fails(delta):
    mask, support, calib = _good_mask()
    with pytest.raises(AssertionError, match="expected"):
        check_mask(mask, support, calib, COUNT + delta, RADIUS, distance=False)


# Python against Rust: same parameters, many seeds, compare distributions.
from spectramr.data.transforms import rep_mask_patterns as rmp  # noqa: E402
from spectramr.infrastructure.physics.sampling import MaskGenerator  # noqa: E402
from spectramr.infrastructure.physics.sampling.mask_generator import poisson_backend  # noqa: E402

CH, CW, SEEDS, R = 64, 56, 48, 4.0


def _band_profile(masks: np.ndarray, rho_bins: int = 5) -> np.ndarray:
    """Per-sample sampled fraction of the support in rho bands: ``(N, rho_bins)``."""
    ky = (np.arange(CH) - CH // 2) / (CH / 2)
    kx = (np.arange(CW) - CW // 2) / (CW / 2)
    r = np.minimum(np.hypot(ky[:, None], kx[None, :]), 1.0)
    band = np.minimum((r * rho_bins).astype(int), rho_bins - 1)
    support = _comparison_grids()[0]
    out = np.empty((len(masks), rho_bins))
    for b in range(rho_bins):
        sel = (band == b) & support
        out[:, b] = masks[:, sel].mean(axis=1)
    return out


def _comparison_grids():
    support = np.zeros((CH, CW), dtype=bool)
    support[:, 6 : CW - 6] = True  # M4Raw-like zero-filled phase-encode edges
    calib = rmp.calibration_region(CH, CW, 0.08).numpy() & support
    return support, calib


def _assert_same_mean(py: np.ndarray, rs: np.ndarray, what: str, sigmas: float = 5.0) -> None:
    se = np.sqrt(py.var(axis=0, ddof=1) / len(py) + rs.var(axis=0, ddof=1) / len(rs))
    gap = np.abs(py.mean(axis=0) - rs.mean(axis=0))
    assert (gap <= sigmas * se + 1e-3).all(), f"{what}: gap {gap} vs {sigmas} SE {sigmas * se}"


@pytest.fixture(scope="module")
def reference():
    """Python's saturated sets and masks on one support, ``SEEDS`` torch seeds each."""
    support, calib = _comparison_grids()
    count = round(int(support.sum()) / R)
    allowed = torch.from_numpy(support & ~calib)
    with pytest.MonkeyPatch.context() as mp:  # the oracle, whatever the run selected
        mp.setattr(poisson_backend, "POISSON_BACKEND", "python")
        radius = rmp._poisson_radius(allowed, count - int(calib.sum()))
        core = [
            MaskGenerator.variable_density_poisson_disc(allowed, radius, _gen(s))
            for s in range(SEEDS)
        ]
        s_t, c_t = torch.from_numpy(support), torch.from_numpy(calib)
        masks = [rmp._draw_poisson(s_t, c_t, count, _gen(SEEDS + s)) for s in range(SEEDS)]
    return support, calib, count, radius, np.stack(core), np.stack(masks)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_rust_matches_python_in_distribution(reference):
    support, calib, count, radius, py_core, py_masks = reference
    allowed = support & ~calib
    assert native.masks.poisson_radius(allowed, count - int(calib.sum())) == pytest.approx(
        radius, rel=0.15
    )
    rs_core = native.masks.poisson_disc(allowed, radius, SEEDS, seed=1234)
    for k in py_core:  # positive control: Python's own output passes the same checker
        check_distance_rule(k, q_map(CH, CW, radius))
    counts = [c.sum(axis=(1, 2))[:, None].astype(float) for c in (py_core, rs_core)]
    _assert_same_mean(*counts, "saturated count")
    _assert_same_mean(_band_profile(py_core), _band_profile(rs_core), "core density profile")

    rs_masks, _ = native.masks.poisson_masks(support, calib, count, radius, SEEDS, seed=1234)
    py_r = support.sum() / py_masks.sum(axis=(1, 2))
    rs_r = support.sum() / rs_masks.sum(axis=(1, 2))
    assert py_r.mean() == pytest.approx(rs_r.mean(), rel=1e-9)
    assert abs(rs_r.mean() / R - 1) <= rmp.R_TOLERANCE
    _assert_same_mean(_band_profile(py_masks), _band_profile(rs_masks), "mask density profile")
    _assert_same_mean(py_masks.mean(axis=1), rs_masks.mean(axis=1), "column profile")


@pytest.mark.parametrize("slope", [2.5, 3.5])
def test_planted_wrong_density_slope_fails_the_comparison(reference, slope):
    support, calib, _, radius, py_core, _ = reference
    rs_core = native.masks.poisson_disc(support & ~calib, radius, SEEDS, seed=1234, density_slope=slope)
    with pytest.raises(AssertionError, match="density profile"):
        _assert_same_mean(_band_profile(py_core), _band_profile(rs_core), "core density profile")


def test_fork_after_parent_ran():
    """A DataLoader worker forked after the parent drew a batch must draw again, not hang."""
    import os
    import signal

    allowed = np.ones((64, 64), bool)
    out = np.zeros((4, 64, 64), bool)
    native.masks.poisson_disc_into(allowed, 3.0, out, 7)  # the parent runs the batched path first
    want = out.copy()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            again = np.zeros_like(out)
            native.masks.poisson_disc_into(allowed, 3.0, again, 7)
            ok = bool((again == want).all())
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
