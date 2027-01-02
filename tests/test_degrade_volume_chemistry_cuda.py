"""The metal, chemical-shift, flow and gradient-hardware volume axes on a device batch
(``spectramr_io.gpu_volume``) against the host call, which the owner's outputs hold
(``test_degrade_volume_chemistry.py``). Both run one host plan, so only the arithmetic can differ.
These tests run on a GPU node and skip elsewhere."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import gpu

pytestmark = pytest.mark.skipif(
    not (
        gpu.available() and torch.cuda.is_available() and hasattr(nat._native, "gpu_degrade_volume")
    ),
    reason="needs a CUDA device and a --features cuda build",
)
SEED = 20261230
VOX = [3.0, 1.5, 1.2]
GEOMS = {
    "ms": {"mode": "multislice_2d", "voxel_mm": VOX, "slice_thickness_mm": 2.2},
    "ms_seq": {"mode": "multislice_2d", "slice_order": "sequential", "b0_axis": "pe"},
    "vol": {"mode": "volume_3d", "voxel_mm": VOX, "line_order": "centric"},
    "vol_kz": {"mode": "volume_3d", "line_order": "kz_inner", "b0_axis": "ro"},
}
SHAPES = [(2, 2, 7, 24, 20), (1, 3, 5, 17, 13), (2, 1, 1, 9, 16)]
OFFRES = "offres_blur_noncartesian"
# Relative to the largest host value; 0 is bitwise.
CASES = [
    ("metal_artifact", {}, 0.0),
    ("metal_artifact", {"gradient_echo": True, "max_radius_mm": 9.0}, 5e-6),  # pow and sin
    ("metal_artifact", {"max_radius_mm": 9.0, "rf_bandwidth_hz": 400.0}, 0.0),
    ("chemical_shift_phase", {"fat_fraction": 0.5}, 0.0),
    ("flow_ghosts", {}, 2e-6),
    ("flow_voids", {}, 0.0),
    ("b0_drift", {}, 2e-6),
    ("b0_drift", {"sequence": "epi", "esp_s": 0.0007}, 2e-6),
    ("gradient_delay", {}, 2e-6),
    ("gradwarp_residual", {"eps_max": 2.0}, 0.0),
    (OFFRES, {}, 2e-5),
]
AXES = sorted({c[0] for c in CASES})


def _x(shape, dtype="complex64"):
    rng = np.random.default_rng(sum(shape))
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z[..., 3:9, 4:10] += 3.0
    return z.astype(np.complex64) if dtype == "complex64" else z.real.astype(np.float32).copy()


def _host(axis, x, theta, geom, options=None, inputs=None):
    out = np.empty_like(x)
    nat._native.degrade_volume_into(axis, x, out, theta, SEED, geom, options or None, None, inputs)
    return out


def _dev(axis, x, theta, geom, options=None, inputs=None):
    from spectramr_io.gpu_volume import degrade_volume

    y = degrade_volume(
        axis, torch.from_numpy(x).cuda(), theta, SEED, geom, options=options or None, inputs=inputs
    )
    return y.cpu().numpy()


def _check(label, got, want, tol):
    err = float(np.abs(got - want).max()) / max(float(np.abs(want).max()), 1e-30)
    print(f"{label}: {err:.1e}")
    assert got.dtype == want.dtype
    assert err <= tol, label


@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("gid", sorted(GEOMS))
@pytest.mark.parametrize(
    ("axis", "options", "tol"), CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)]
)
def test_device_matches_the_host(axis, options, tol, gid, shape, dtype):
    x = _x(shape, dtype)
    for theta in (1.0, 0.5):
        want = _host(axis, x, theta, GEOMS[gid], options)
        got = _dev(axis, x, theta, GEOMS[gid], options)
        _check(f"{axis} {gid} {dtype} {theta}", got, want, tol)


@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("gid", ["ms", "vol"])
@pytest.mark.parametrize("axis", AXES)
def test_theta_zero_is_the_hosts(axis, gid, dtype):
    x = _x(SHAPES[0], dtype)
    want = _host(axis, x, 0.0, GEOMS[gid])
    np.testing.assert_array_equal(_dev(axis, x, 0.0, GEOMS[gid]), want)
    np.testing.assert_array_equal(np.abs(want), np.abs(x))


def _inputs(name, shape, maps):
    b, _, d, h, w = shape
    rng = np.random.default_rng(3)
    if name == "b0_map_hz":
        return {name: rng.normal(0.0, 80.0, (b, maps, d, h, w)).astype(np.float32)}
    if name == "trajectory":
        k = np.linspace(-np.pi, np.pi, 16, endpoint=False)
        a = np.arange(9) * 2.39996
        traj = np.stack([np.outer(np.cos(a), k), np.outer(np.sin(a), k)]).reshape(2, -1)
        times = np.tile(k / (2 * np.pi) * 6e-3, 9)
        return {name: traj.astype(np.float32), "readout_times_s": times.astype(np.float32)}
    return {name: rng.uniform(0.0, 1.0, (maps, 1, d, h, w)).astype(np.float32)}


@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("gid", ["ms", "vol"])
@pytest.mark.parametrize(
    ("axis", "name", "maps", "options", "tol"),
    [
        ("chemical_shift_phase", "fat_map", 1, {}, 0.0),
        ("chemical_shift_phase", "fat_map", 2, {}, 0.0),
        ("flow_ghosts", "vessel_map", 1, {}, 2e-6),
        ("flow_voids", "vessel_map", 2, {}, 0.0),
        (OFFRES, "b0_map_hz", 1, {}, 2e-5),
        (OFFRES, "b0_map_hz", 2, {}, 2e-5),
        (OFFRES, "trajectory", 0, {"samples_per_spoke": 16}, 2e-5),
    ],
)
def test_inputs_reach_the_device(axis, name, maps, options, tol, gid, dtype):
    x, inputs = _x(SHAPES[0], dtype), _inputs(name, SHAPES[0], maps)
    want = _host(axis, x, 0.8, GEOMS[gid], options, inputs)
    got = _dev(axis, x, 0.8, GEOMS[gid], options, inputs)
    _check(f"{axis} {name} {gid} {dtype}", got, want, tol)


def test_refusals_are_the_hosts():
    x = _x(SHAPES[0])
    for axis, options, match in [
        ("metal_artifact", {"te_ms": 0.0}, "te_ms must be > 0"),
        ("chemical_shift_phase", {"fat_fraction": 1.5}, "fat_fraction must be in"),
        ("flow_ghosts", {"tr_ms": 0.0}, "tr_ms must be"),
        ("b0_drift", {"sequence": "epi"}, "needs the echo spacing"),
        ("gradwarp_residual", {"eps_max": -1.0}, "eps_max must be >= 0"),
        (OFFRES, {"t_ro_ms": 0.0}, "t_ro_ms must be positive"),
    ]:
        for run in (_host, _dev):
            with pytest.raises(ValueError, match=match):
                run(axis, x, 0.5, GEOMS["vol"], options)


@pytest.mark.parametrize("gid", ["ms", "vol"])
@pytest.mark.parametrize("axis", AXES)
def test_deterministic_and_never_syncs(axis, gid):
    from spectramr_io.gpu_volume import degrade_volume

    x = torch.from_numpy(_x(SHAPES[0])).cuda()
    degrade_volume(axis, x, 0.7, SEED, GEOMS[gid])  # compile and plan outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = degrade_volume(axis, x, 0.7, SEED, GEOMS[gid])
        b = degrade_volume(axis, x, 0.7, SEED, GEOMS[gid])
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(a.view(torch.float32), b.view(torch.float32))
