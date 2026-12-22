"""The receive chain's volume realisations: the owner's outputs given its draws
(``gen_degrade_volume_receive_golden.py``), the draw-free properties and the refusals. Native
draws are compared with a live owner tree in distribution, when one is on the path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLD = np.load(Path(__file__).parent / "goldens" / "degrade_volume_receive_golden.npz")
SEED, THETA = int(GOLD["seed"]), float(GOLD["theta"])
X = GOLD["x"]
GEOMS = {
    "ms": {"mode": "multislice_2d"},
    "vol": {"mode": "volume_3d"},
    "centric": {"mode": "volume_3d", "line_order": "centric"},
}
OPTIONS = {
    "antialias_noise": ("antialias_rolloff", {"noise_sigma": 0.1}),
    "coil_dropout_partial": ("coil_dropout", {"mode": "partial"}),
}
CASES = sorted(k for k in GOLD.files if "__" in k and not k.startswith("draw__"))
AXES = [
    "adc_clipping",
    "adc_quantization",
    "antialias_rolloff",
    "coil_dropout",
    "correlated_coil_noise",
    "emi_burst",
    "receiver_gain_drift",
]


def _volume(axis, x, geom, theta=THETA, options=None, draws=None, seed=SEED, inputs=None):
    out = np.empty_like(x)
    nat.degrade_volume_into(axis, x, out, theta, seed, geom, options, draws, inputs)
    return out


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("key", CASES)
def test_the_owners_output_given_its_draws(key):
    case, mode = key.split("__")
    axis, options = OPTIONS.get(case, (case, None))
    prefix = f"draw__{case}__"
    draws = {k[len(prefix) :]: GOLD[k] for k in GOLD.files if k.startswith(prefix)}
    got = _volume(axis, X, GEOMS[mode], options=options, draws=draws or None)
    assert _relmax(got, GOLD[key]) <= 1e-6


@pytest.mark.parametrize("geom", GEOMS.values(), ids=list(GEOMS))
@pytest.mark.parametrize("axis", AXES)
def test_theta_zero_is_the_input_and_a_call_repeats(axis, geom):
    np.testing.assert_array_equal(_volume(axis, X, geom, theta=0.0), X)
    a = _volume(axis, X, geom)
    np.testing.assert_array_equal(a, _volume(axis, X, geom))
    assert _relmax(a, X) > 1e-3
    real = np.abs(X).astype(np.float32)
    assert _volume(axis, real, geom).dtype == np.float32


@pytest.mark.parametrize("axis", ["coil_dropout", "correlated_coil_noise"])
def test_one_coil_is_refused_as_the_owner(axis):
    with pytest.raises(ValueError, match="requires input multicoil"):
        _volume(axis, X[:, :1].copy(), GEOMS["ms"])


def test_refusals():
    with pytest.raises(ValueError, match="n_coils=8 but the input has 4"):
        _volume("coil_dropout", X, GEOMS["vol"], options={"n_coils": 8})
    with pytest.raises(ValueError, match="frac_max must be <= 1"):
        _volume("emi_burst", X, GEOMS["ms"], options={"frac_max": 2.0})
    with pytest.raises(ValueError, match="pass one"):
        _volume("adc_clipping", X, GEOMS["ms"], options={"depth": 0.5, "min_clip_level": 0.2})
    draws = {"re": GOLD["draw__antialias_noise__re"], "im": GOLD["draw__antialias_noise__im"]}
    with pytest.raises(ValueError, match="no injected draws in volume_3d"):
        _volume("antialias_rolloff", X, GEOMS["vol"], options={"noise_sigma": 0.1}, draws=draws)


@pytest.mark.parametrize("mode", ["ms", "vol"])
@pytest.mark.parametrize(
    "case",
    ["receiver_gain_drift", "coil_dropout_partial", "emi_burst", "correlated_coil_noise"],
)
def test_native_draws_match_the_owners_in_distribution(case, mode):
    torch = pytest.importorskip("torch")
    reg = pytest.importorskip("spectramr.infrastructure.physics.degradations.registry")
    g = pytest.importorskip("spectramr.infrastructure.physics.degradations.geometry")
    stats = pytest.importorskip("scipy.stats")
    axis, options = OPTIONS.get(case, (case, None))
    geom = g.AcquisitionGeometry(g.AcquisitionMode(GEOMS[mode]["mode"]), None)
    own, rust = [], []
    for seed in range(200):
        y = reg.apply_degradation(
            axis, torch.from_numpy(X), THETA, seed, geometry=geom, **(options or {})
        ).numpy()
        own.append(float(np.linalg.norm(y - X)))
        mine = _volume(axis, X, GEOMS[mode], options=options, seed=seed)
        rust.append(float(np.linalg.norm(mine - X)))
    assert stats.ks_2samp(own, rust).pvalue > 1e-3, (np.mean(own), np.mean(rust))
