"""The transmit, contrast and parallel-imaging volume axes on a device batch against the host call.

Both run one host plan, so the native draws agree and only the arithmetic can differ. These tests
run on a GPU node and skip elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _volume_contrast_cases import CASES, COMPLEX, GEOMS, KEEP_REAL, arguments, case_id, relmax
from spectramr_io import gpu, gpu_status

pytestmark = pytest.mark.skipif(
    not (
        gpu.available() and torch.cuda.is_available() and hasattr(nat._native, "gpu_degrade_volume")
    ),
    reason="needs a CUDA device and a --features cuda build",
)
SEED = 20261218
# The slice kernels' bounds: 1e-5 for the fields, 2e-5 for the parallel-imaging solves.
TOL = dict.fromkeys(KEEP_REAL | {"sar_limited_flip"}, 1e-5) | {
    "gfactor_noise": 2e-5,
    "pi_residual_aliasing": 2e-5,
}
SHAPES = [(2, 4, 7, 24, 20), (1, 4, 5, 17, 13)]


def _pair(axis, x, theta, geom, options=None, inputs=None):
    """The host's output and the device's."""
    from spectramr_io.gpu_volume import degrade_volume

    want = np.empty_like(x)
    nat.degrade_volume_into(axis, x, want, theta, SEED, geom, options, None, inputs)
    got = degrade_volume(
        axis, torch.from_numpy(x).cuda(), theta, SEED, geom, options=options, inputs=inputs
    )
    gpu_status.check()
    return want, got.cpu().numpy()


def _x(shape, dtype="complex64"):
    rng = np.random.default_rng(sum(shape))
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z[..., 3:9, 4:10] += 3.0
    return z.astype(np.complex64) if dtype == "complex64" else z.real.astype(np.float32)


def _needs(axis, shape):
    b, c, d, h, w = shape
    rng = np.random.default_rng(1)
    t1 = rng.uniform(300, 2500, (b, 1, d, h, w)).astype(np.float32)
    if axis == "imperfect_inversion":
        pd = rng.uniform(0.2, 1.0, (c, d, h, w)).astype(np.float32)
        return {"ti_ms": 150.0}, {"qmaps.t1": t1, "qmaps.pd": pd}
    if axis == "field_contrast":
        return None, {"qmaps.t1": t1, "qmaps.t2": t1 * np.float32(0.08)}
    return None, None


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_every_golden_case_matches_the_host(case):
    x, options, inputs, _, _ = arguments(case)
    want, got = _pair(case["axis"], x.copy(), case["theta"], GEOMS[case["mode"]], options, inputs)
    assert got.dtype == want.dtype
    if case["theta"] == 0.0:
        np.testing.assert_array_equal(got, want)
    assert relmax(got, want) <= TOL[case["axis"]]


@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("mode", sorted(GEOMS))
@pytest.mark.parametrize("axis", sorted(TOL))
def test_device_matches_the_host(axis, mode, shape, dtype):
    options, inputs = _needs(axis, shape)
    worst = 0.0
    for theta in (1.0, 0.35):
        want, got = _pair(axis, _x(shape, dtype), theta, GEOMS[mode], options, inputs)
        worst = max(worst, relmax(got, want))
    print(f"{axis} {mode} {shape} {dtype}: {worst:.2e}")
    assert worst <= TOL[axis]


@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
@pytest.mark.parametrize(
    ("coils", "acceleration", "shift"), [(4, (2, 2), None), (12, (3, 3), 0), (34, (2, 1), None)]
)
def test_caipi_and_the_general_solve_match_the_host(axis, coils, acceleration, shift):
    """R = 9 and 34 coils are past the fixed-size kernels."""
    x = _x((1, coils, 6, 12, 10))
    options = {"acceleration": acceleration}
    if axis == "gfactor_noise":
        options["n_coils"] = coils
    if shift is not None:
        options["caipi_shift"] = shift
    want, got = _pair(axis, x, 0.8, GEOMS["vol"], options)
    assert relmax(got, want) <= TOL[axis]


@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
def test_a_singular_solve_is_reported_by_the_status_check(axis):
    from spectramr_io.gpu_volume import degrade_volume

    shape = (1, 2, 3, 12, 10)
    maps = np.zeros((1, 2, *shape[2:]), np.complex64)
    kw = {"inputs": {"coil_maps": maps}}
    with pytest.raises(ValueError, match="singular"):
        nat.degrade_volume_into(
            axis, _x(shape), np.empty(shape, np.complex64), 0.5, SEED, GEOMS["vol"], None, None,
            kw["inputs"],
        )  # fmt: skip
    degrade_volume(axis, torch.from_numpy(_x(shape)).cuda(), 0.5, SEED, GEOMS["vol"], **kw)
    with pytest.raises(Exception, match="singular"):
        gpu_status.check()


@pytest.mark.parametrize("axis", sorted(KEEP_REAL | COMPLEX))
def test_it_is_deterministic_and_never_syncs(axis):
    from spectramr_io.gpu_volume import degrade_volume

    options, inputs = _needs(axis, SHAPES[0])
    x = torch.from_numpy(_x(SHAPES[0])).cuda()

    def run():
        return degrade_volume(axis, x, 0.7, SEED, GEOMS["vol"], options=options, inputs=inputs)

    run()  # compile and plan outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a, b = run(), run()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(a.view(torch.float32), b.view(torch.float32))


def test_refusals_are_the_hosts():
    for axis, options, match in [
        ("gfactor_noise", {"acceleration": (4, 2), "caipi_shift": 1}, "divisible by R_z"),
        ("pi_residual_aliasing", {"acceleration": (5, 1)}, "needs at least 5 coils"),
        ("imperfect_inversion", {"ti_ms": 150.0}, "requires input qmaps"),
    ]:
        from spectramr_io.gpu_volume import degrade_volume

        for x in (_x((1, 4, 3, 18, 10)), torch.from_numpy(_x((1, 4, 3, 18, 10))).cuda()):
            with pytest.raises(ValueError, match=match):
                degrade_volume(axis, x, 0.5, SEED, GEOMS["vol"], options=options)
