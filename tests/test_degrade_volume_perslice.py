"""The folded volume axes: the owner's per-slice outputs (``gen_degrade_volume_perslice_golden.py``)
and the 2-D call on ``(B, C D, H, W)``, which each of them is."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLD = np.load(Path(__file__).parent / "goldens" / "degrade_volume_perslice_golden.npz")
SEED, THETA = int(GOLD["seed"]), float(GOLD["theta"])
X = GOLD["x"]
MS, VOL = {"mode": "multislice_2d"}, {"mode": "volume_3d"}
CASES = sorted(k for k in GOLD.files if "__" in k and not k.startswith("fatmap"))
AXES = sorted({k.split("__")[0] for k in CASES})
# The 3-D realisations of these are ported (``test_degrade_volume_kspace.py``).
KSPACE = {
    "cartesian_undersamp", "vd_undersamp", "vd_cartesian", "gibbs", "eddy", "partial_fourier",
    "iq_ghost", "recon_apodization", "zero_fill_interp",
}  # fmt: skip
MS_ONLY = sorted(a for a in AXES if f"{a}__vol" not in CASES and a not in KSPACE)


def _volume(axis, x, geom, theta=THETA, inputs=None, options=None):
    out = np.empty_like(x)
    nat.degrade_volume_into(axis, x, out, theta, SEED, geom, options, None, inputs)
    return out


def _slice(axis, x, theta=THETA, inputs=None, options=None):
    b, c, d, h, w = x.shape
    flat = np.ascontiguousarray(x.reshape(b, c * d, h, w))
    out = np.empty_like(flat)
    nat.degrade_into(
        "physics_registry", axis, flat, out, theta, SEED, options=options, inputs=inputs
    )
    return out.reshape(x.shape)


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("case", CASES)
def test_the_owners_volume_output(case):
    axis, mode = case.split("__")
    got = _volume(axis, X, MS if mode == "ms" else VOL)
    assert _relmax(got, GOLD[case]) <= 1e-6


@pytest.mark.parametrize("axis", AXES)
def test_it_is_the_slice_call_on_the_folded_volume(axis):
    for x in (X, np.abs(X).astype(np.float32)):
        np.testing.assert_array_equal(_volume(axis, x, MS), _slice(axis, x))


@pytest.mark.parametrize("mode", ["ms", "vol"])
def test_a_fat_map_is_folded_with_the_volume(mode):
    fat = GOLD["fat_fraction_map"]
    geom = MS if mode == "ms" else VOL
    got = _volume("chemical_shift", X, geom, inputs={"fat_fraction_map": fat})
    assert _relmax(got, GOLD[f"fatmap__{mode}"]) <= 1e-6
    per_coil = np.ascontiguousarray(np.broadcast_to(fat, X.shape))
    same = _volume("chemical_shift", X, geom, inputs={"fat_fraction_map": per_coil})
    np.testing.assert_array_equal(same, got)


@pytest.mark.parametrize("axis", MS_ONLY)
def test_the_unported_3d_realisation_is_refused_by_name(axis):
    with pytest.raises(ValueError, match="no volume_3d realisation"):
        _volume(axis, X, VOL)


def test_refusals_are_the_slice_calls():
    with pytest.raises(ValueError, match=r"\(B, 1\|C, D, H, W\)"):
        _volume("chemical_shift", X, MS, inputs={"fat_fraction_map": GOLD["fat_fraction_map"][0]})
    with pytest.raises(TypeError, match="takes no input"):
        _volume("gibbs", X, MS, inputs={"fat_fraction_map": GOLD["fat_fraction_map"]})
    with pytest.raises(TypeError, match="nope"):
        _volume("gibbs", X, MS, options={"nope": 1.0})
    with pytest.raises(ValueError, match="needs a master seed"):
        nat.degrade_volume_into("gibbs", X, np.empty_like(X), THETA, None, MS)
