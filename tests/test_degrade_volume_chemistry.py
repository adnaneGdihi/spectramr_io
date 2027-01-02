"""The metal, chemical-shift, flow and gradient-hardware axes on a volume against the owner's torch
outputs in both modes (``gen_degrade_volume_chemistry_golden.py``), with the owner's recorded draws;
then what native draws must satisfy, and the owner's refusals."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLD = np.load(Path(__file__).parent / "goldens" / "degrade_volume_chemistry_golden.npz")
SEED = int(GOLD["seed"])
SHAPES, GEOMS, VARIANTS = ast.literal_eval(str(GOLD["spec"]))
OFFRES = "offres_blur_noncartesian"
# Relative to the largest output value.
TOL = {
    "metal_artifact": 4e-6,  # a gradient echo's pow and sin; else bitwise
    "chemical_shift_phase": 1e-6,
    "flow_ghosts": 1e-6,
    "flow_voids": 2e-7,
    "b0_drift": 1e-6,
    "gradient_delay": 1e-6,
    "gradwarp_residual": 2e-7,
    OFFRES: 2e-6,
}
SIGNED = {"metal_artifact", "chemical_shift_phase", "flow_voids", OFFRES}


def _run(axis, x, theta, geom, options=None, draws=None, inputs=None):
    out = np.empty_like(x)
    nat._native.degrade_volume_into(
        axis, x, out, theta, SEED, geom, options or None, draws or None, inputs or None
    )
    return out


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("key", [str(k) for k in GOLD["cases"]])
def test_the_owners_output(key):
    axis, sid, i, gid, dtype, theta = key.split("|")
    options, names = VARIANTS[axis][int(i)]
    inputs = {k: GOLD[f"in|{sid}|{k}"] for k in names}
    x, want = GOLD[f"x|{sid}|{dtype}"], GOLD[f"y|{key}"]
    if float(theta) == 0.0:
        got = _run(axis, x, 0.0, GEOMS[gid], options, inputs=inputs)
        assert bool(want) == (axis in SIGNED)
        np.testing.assert_array_equal(got, x if want else np.abs(x))
        return
    prefix = f"d|{axis}|{sid}|{i}|"
    draws = {k[len(prefix) :]: GOLD[k] for k in GOLD.files if k.startswith(prefix)}
    got = _run(axis, x, float(theta), GEOMS[gid], options, draws, inputs)
    err = _relmax(got, want)
    print(f"{key} {err:.1e}")
    assert got.dtype == want.dtype
    assert err <= TOL[axis]


def _noise(shape, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("gid", ["ms", "vol"])
@pytest.mark.parametrize("axis", sorted(VARIANTS))
def test_a_sample_does_not_depend_on_the_batch_or_the_threads(axis, gid):
    x = _noise((2, 2, 5, 12, 10))
    both = _run(axis, x, 0.8, GEOMS[gid])
    assert _relmax(both, x) > 1e-4
    assert _relmax(both[1:], x[1:]) > 1e-4
    assert _relmax(both[:1], _run(axis, x[:1].copy(), 0.8, GEOMS[gid])) <= 1e-6
    np.testing.assert_array_equal(both, _run(axis, x, 0.8, GEOMS[gid]))


@pytest.mark.parametrize("gid", ["ms", "vol"])
@pytest.mark.parametrize("axis", sorted(VARIANTS))
def test_a_real_input_is_the_lifted_one_in_the_owners_domain(axis, gid):
    x = _noise((1, 2, 4, 9, 8)).real.copy()
    z = _run(axis, x.astype(np.complex64), 0.7, GEOMS[gid])
    want = z.real if axis in SIGNED - {OFFRES} else np.abs(z)
    got = _run(axis, x, 0.7, GEOMS[gid])
    assert got.dtype == np.float32
    assert _relmax(got, want) <= 1e-6


def test_metal_moves_signal_across_slices_only_in_a_multislice_stack():
    x = np.zeros((1, 1, 6, 24, 24), np.complex64)
    x[:, :, 2] = 1.0
    options = {"max_radius_mm": 8.0, "rf_bandwidth_hz": 300.0}
    vol = _run("metal_artifact", x, 1.0, GEOMS["vol"], options)
    ms = _run("metal_artifact", x, 1.0, GEOMS["ms"], options)
    others = [0, 1, 3, 4, 5]
    assert np.abs(vol[:, :, others]).max() == 0.0
    assert np.abs(ms[:, :, others]).max() > 1e-3


def test_an_epi_drift_is_one_shift_per_slice_and_the_last_slice_moves_most():
    x = np.zeros((1, 1, 4, 32, 8), np.complex64)
    x[..., 16, :] = 1.0
    geom = {"mode": "multislice_2d", "slice_order": "sequential"}
    # 50 Hz over 32 lines of 1.25 ms is a shift of two lines.
    options = {"sequence": "epi", "esp_s": 0.00125}
    y = np.abs(_run("b0_drift", x, 1.0, geom, options))[0, 0, :, :, 0]
    assert y[-1].argmax() == 14
    centre = (y**2 * np.arange(32)).sum(1) / (y**2).sum(1)
    assert (np.diff(centre) < 0).all()


@pytest.mark.parametrize(
    ("axis", "gid", "options", "inputs", "match"),
    [
        ("metal_artifact", "vol", {"max_radius_mm": 0.0}, {}, "max_radius_mm must be > 0"),
        ("metal_artifact", "ms", {"delta_chi_ppm": 0.0}, {}, "finite and non-zero"),
        ("chemical_shift_phase", "vol", {"fat_fraction": 1.5}, {}, r"fat_fraction must be in"),
        ("chemical_shift_phase", "ms", {}, {"fat_map": (1, 2, 4, 6, 6)}, "fat_map must be"),
        ("chemical_shift_phase", "ms", {}, {"fat_map": (1, 1, 4, 6, 5)}, "fat_map .* != "),
        ("flow_ghosts", "vol", {"tr_ms": 0.0}, {}, "tr_ms must be a finite number > 0"),
        ("flow_voids", "ms", {"te_ms": -1.0}, {}, "te_ms must be a finite number > 0"),
        ("flow_voids", "ms", {}, {"vessel_map": (1, 1, 6, 6)}, "flow_voids: .* rank 5"),
        ("flow_ghosts", "ms", {}, {"vessel_map": (1, 1, 3, 6, 6)}, "does not broadcast"),
        ("b0_drift", "vol", {"bw_hz_per_px": 0.0}, {}, "bw_hz_per_px must be > 0"),
        ("b0_drift", "vol", {"sequence": "spiral"}, {}, "sequence must be one of"),
        ("b0_drift", "ms", {"sequence": "epi"}, {}, "needs the echo spacing"),
        ("b0_drift", "ms", {"max_offset_hz": -1.0}, {}, "max_offset_hz must be >= 0"),
        ("gradient_delay", "vol", {"max_delay_dwell": -0.1}, {}, "max_delay_dwell must be >= 0"),
        ("gradwarp_residual", "ms", {"eps_max": -0.1}, {}, "eps_max must be >= 0"),
        (OFFRES, "vol", {"t_ro_ms": 0.0}, {}, "t_ro_ms must be positive"),
        (OFFRES, "vol", {"n_spokes": 0}, {}, "n_spokes >= 1"),
        (OFFRES, "vol", {}, {"b0_map_hz": (1, 1, 6, 6)}, r"b0_map_hz must be \(B\|1, 1\|C"),
        (OFFRES, "ms", {}, {"b0_map_hz": (1, 1, 6, 6)}, "volume kwarg 'b0_map_hz'|b0_map_hz"),
        (OFFRES, "vol", {}, {"trajectory": (2, 20)}, "needs readout_times_s"),
    ],
)
def test_the_owners_refusals(axis, gid, options, inputs, match):
    given = {k: np.ones(s, np.float32) for k, s in inputs.items()}
    with pytest.raises(ValueError, match=match):
        _run(axis, _noise((1, 1, 4, 6, 6)), 0.5, GEOMS[gid], options, inputs=given)


def test_a_slice_gap_wider_than_the_pitch_is_refused():
    geom = {"mode": "multislice_2d", "voxel_mm": [2.0, 1.0, 1.0], "slice_gap_mm": 2.5}
    with pytest.raises(ValueError, match=r"- slice_gap_mm = -0\.5 mm is not positive"):
        _run("flow_voids", _noise((1, 1, 4, 6, 6)), 0.5, geom)
