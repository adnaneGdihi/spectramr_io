"""D64 gfactor_noise and D65 pi_residual_aliasing on the CUDA device stage against the host:
R > 2 with padded alias sets, more than 32 coils or R > 8 (the workspace solve), the coil_maps
input (batch 1 and B), coil_covariance, non-finite input, and a singular solve, which the host
raises and the device reports through its status."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
from test_degrade_cuda import _poison, assert_nonfinite_match  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
REG, SEED, TH = "physics_registry", 20261211, 0.7
OPS = ["gfactor_noise", "pi_residual_aliasing"]


def _x(shape):
    rng = np.random.default_rng(sum(shape))
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _inputs(kind, shape, coils=None):
    b, c, h, w = shape
    c = coils or c
    rng = np.random.default_rng(5)
    inp = {"voxel_mm": [1.0, 1.2, 0.9]}
    if kind in ("maps1", "mapsB"):
        n = 1 if kind == "maps1" else b
        m = rng.standard_normal((n, c, h, w)) + 1j * rng.standard_normal((n, c, h, w))
        inp["coil_maps"] = m.astype(np.complex64)
    if kind == "cov":
        a = rng.standard_normal((c, c))
        inp["coil_covariance"] = (a @ a.T + c * np.eye(c)).astype(np.float64)
    return inp


def _opts(axis, kind, shape, r):
    """D64's coils are n_coils (default 8), not x's: a covariance sized to x's channels, or a
    seeded case past the default, names them."""
    opts = {"acceleration": [r, 1]}
    if axis == "gfactor_noise" and (kind == "cov" or (kind == "seeded" and r > 8)):
        opts["n_coils"] = shape[1] if kind == "cov" else shape[1] + 1
    return opts


def _pair(axis, x, opts, inputs):
    ref = np.empty_like(x)
    nat.degrade_into(REG, axis, x, ref, TH, SEED, options=opts, inputs=inputs)
    got = gpu.degrade(REG, axis, torch.from_numpy(x).cuda(), TH, SEED, options=opts, inputs=inputs)
    gpu.check()
    return ref, got.cpu().numpy()


@GPU
@pytest.mark.parametrize("axis", OPS)
@pytest.mark.parametrize("r", [2, 3, 4])
@pytest.mark.parametrize("kind", ["seeded", "maps1", "mapsB", "cov"])
@pytest.mark.parametrize("shape", [(2, 4, 64, 48), (2, 5, 33, 47)])
def test_sense_matches_host(axis, r, kind, shape) -> None:
    x = _x(shape)
    ref, got = _pair(axis, x, _opts(axis, kind, shape, r), _inputs(kind, shape))
    err = float(np.abs(got - ref).max()) / float(np.abs(ref).max())
    print(f"{axis} R={r} {kind} {shape}: rel {err:.3e}")
    assert err <= 2e-5


# Past 32 coils or R = 8 the solve runs on workspace arrays; the last case spans two chunks.
LARGE = [
    ((2, 40, 32, 24), 2, "cov"),
    ((2, 12, 40, 24), 10, "seeded"),
    ((1, 36, 30, 20), 9, "mapsB"),
    ((2, 40, 200, 360), 10, "seeded"),
]


@GPU
@pytest.mark.parametrize("axis", OPS)
@pytest.mark.parametrize(("shape", "r", "kind"), LARGE, ids=lambda v: str(v))
def test_sense_past_the_fixed_size_solve_matches_host(axis, shape, r, kind) -> None:
    x = _x(shape)
    ref, got = _pair(axis, x, _opts(axis, kind, shape, r), _inputs(kind, shape))
    err = float(np.abs(got - ref).max()) / float(np.abs(ref).max())
    print(f"{axis} R={r} {kind} {shape}: rel {err:.3e}")
    assert err <= 2e-5


@GPU
@pytest.mark.parametrize("axis", OPS)
def test_sense_non_finite_lands_where_the_host_puts_it(axis) -> None:
    x = _poison(_x((3, 4, 24, 20)))
    ref, got = _pair(axis, x, {"acceleration": [2, 1]}, _inputs("seeded", x.shape))
    assert_nonfinite_match(got, ref, 2e-5)


@GPU
@pytest.mark.parametrize("axis", OPS)
def test_sense_subnormal_input_is_not_flushed(axis) -> None:
    x = _x((2, 4, 32, 32)) * np.float32(2.0**-132)
    ref, got = _pair(axis, x, {"acceleration": [2, 1]}, _inputs("seeded", x.shape))
    scale = float(np.abs(ref).max())
    assert scale > 0
    assert float(np.abs(got - ref).max()) <= max(2e-5 * scale, 4 * 2.0**-149)


@GPU
@pytest.mark.parametrize("axis", OPS)
def test_a_singular_solve_raises_as_the_host_does(axis) -> None:
    shape = (2, 4, 32, 32)
    x, inp = _x(shape), _inputs("mapsB", shape)
    inp["coil_maps"][1] = 0  # item 1: every set's A_l is zero
    with pytest.raises(ValueError, match="singular"):
        nat.degrade_into(REG, axis, x, np.empty_like(x), TH, SEED, inputs=inp)
    gpu.degrade(REG, axis, torch.from_numpy(x).cuda(), TH, SEED, inputs=inp)
    with pytest.raises(ValueError, match=r"item 1.*singular|singular.*item 1"):
        gpu.check()


# D64's coils are n_coils (default 8) or coil_maps' channels, never x's channels.
@GPU
@pytest.mark.parametrize(("coils", "given"), [(None, False), (6, False), (6, True), (11, True)])
def test_gfactor_coils_differ_from_the_image_channels(coils, given) -> None:
    shape = (2, 3, 36, 28)
    x = _x(shape)
    opts = {"acceleration": [2, 1]} | ({"n_coils": coils} if coils and not given else {})
    inputs = _inputs("mapsB" if given else "seeded", shape, coils)
    ref, got = _pair("gfactor_noise", x, opts, inputs)
    err = float(np.abs(got - ref).max()) / float(np.abs(ref).max())
    print(f"gfactor coils={coils} given={given}: rel {err:.3e}")
    assert err <= 2e-5
