"""``needs_phase`` and ``magnitude_when`` of ``solver_meta``: every method that takes images is run on
its data and on the magnitudes, and has to answer as its row says."""

import numpy as np
import pytest
import torch
from _solver_problems import any_call
from spectramr_io import solvers

META = {n: solvers.solver_meta(n) for n in solvers.list_solvers()}
IMAGES = [n for n, m in META.items() if m["input_domain"] != "kspace"]
H, W = 6, 8
RAMP = np.linspace(0.8, 1.2, H * W).reshape(H, W)
SIGMA = {"noise_sigma": 1e-4}
FAT = {"fat_frequency": [-440.0], "fat_amplitude": [1.0]}


def decays(axis, rate):
    return np.exp(-np.multiply.outer(np.asarray(axis, float), rate * RAMP))


def turned(s):
    """``s`` with a phase per voxel, which its images share, and a misfit that keeps the residual off
    rounding."""
    misfit = 1 + 0.02 * np.cos(np.pi * np.arange(len(s)))[:, None, None]
    phase = np.random.default_rng(0).uniform(-3, 3, s.shape[1:])
    return 100 * s * misfit * np.exp(1j * phase)


def spgr(angles):
    e, a = np.exp(-10 / (900 * RAMP)), np.radians(angles)[:, None, None]
    return np.sin(a) * (1 - e) / (1 - e * np.cos(a))


def bssfp(angles, turn=0.0):
    """A steady state of T1 900 and T2 80 ms at a TR of 5 ms."""
    from test_solvers_bssfp import steady_state

    return steady_state(900 * RAMP, 80 * RAMP, turn, [180.0], angle=angles, tr=5.0, te=2.5)[0]


def echoes(te, hz=30.0, shares=(1.0, 0.0)):
    te = np.asarray(te)[:, None, None] * 1e-3
    return (shares[0] + shares[1] * np.exp(-880j * np.pi * te)) * np.exp(
        2j * np.pi * hz * RAMP * te
    )


def coils(s):
    """Two coils of a series ``(E, H, W)``."""
    return np.stack([s, 0.5j * s], 1)


TE, B = [5.0, 20.0, 40.0, 60.0], [0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 600.0, 800.0]
TIME = np.arange(24) * 2.0
AIF = np.exp(-(((TIME - 10) / 4) ** 2))
TI = [50.0, 200.0, 500.0, 900.0, 1500.0, 3000.0]
ATOMS = np.exp(1j * np.random.default_rng(0).uniform(-3, 3, (16, 12)))
DIRECTIONS = np.random.default_rng(1).standard_normal((12, 3))
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
MP2RAGE = {"ti1": 800.0, "ti2": 2700.0, "tr": 6000.0, "tr_flash": 6.7}
MP2RAGE |= {"flip1": 4.0, "flip2": 5.0, "shots_pre": 35, "shots_post": 72}
CYCLES = np.arange(8) * 45.0
FID = np.exp((2j * np.pi * 40 - 20) * np.arange(32)[:, None, None] * 1e-3) * RAMP * np.exp(1j)


def noisy(shape=(TIME.size, H, W)):
    """A bolus whose noise crosses 0, as a concentration's does."""
    g = np.random.default_rng(2)
    curve = np.convolve(AIF, np.exp(-TIME / 8))[: TIME.size]
    return 0.1 * curve[:, None, None] * RAMP + 0.05 * g.standard_normal(shape)


def cycled():
    from test_solvers_bssfp import steady_state

    return steady_state(900 * RAMP, 80 * RAMP, 20.0, CYCLES, angle=30.0, tr=8.0, te=4.0)


#: Method: the data, its arrays, its options.
CALLS = {
    "mppca": lambda: (turned(decays(TE * 3, 0.01)), {}, {}),
    "linfit": lambda: (noisy()[:4], {"design": [[1, 0], [1, 1], [1, 2], [1, 3]]}, {}),
    "t2_loglin": lambda: (turned(decays(TE, 0.02)), {"te": TE}, {}),
    "adc_loglin": lambda: (turned(decays(B, 1e-3)), {"b_values": B}, {}),
    "r2star_varpro": lambda: (turned(decays(TE, 0.02)), {"te": TE}, {}),
    "pc_velocity": lambda: (
        coils(np.exp(1j * np.stack([0 * RAMP, RAMP]))),
        {"venc": [150.0]},
        {"scheme": "two_point"},
    ),
    "b0_two_echo": lambda: (coils(echoes([2.0, 4.0])), {"te": [2.0, 4.0]}, {}),
    "b0_multi_echo": lambda: (coils(echoes([2.0, 4.0, 6.0])), {"te": [2.0, 4.0, 6.0]}, {}),
    "r2star_b0_lm": lambda: (
        echoes([2.0, 4.0, 6.0, 8.0]),
        {"te": [2.0, 4.0, 6.0, 8.0]},
        {},
    ),
    "t1_ir": lambda: (1 - 2 * decays(TI, 1 / 900), {"ti": TI}, {"data": "complex"}),
    "mrf_match": lambda: (
        np.multiply.outer(ATOMS[3], RAMP),
        {"dictionary": ATOMS, "table": np.arange(16.0)[:, None]},
        {},
    ),
    "t1_vfa": lambda: (
        turned(spgr([4.0, 10.0, 20.0])),
        {"flip_angle": [4.0, 10.0, 20.0]},
        {"tr": 10.0},
    ),
    "dti_wls": lambda: (
        turned(decays([0.0, *(800 * DIRECTIONS**2 @ [1.6, 0.9, 0.4])], 1e-3)),
        {"b_values": [0.0, *[800.0] * 12], "directions": np.vstack([[0, 0, 0], DIRECTIONS])},
        {},
    ),
    "ideal": lambda: (
        echoes([1.2, 2.0, 2.8], shares=(1.0, 0.4)),
        {"te": [1.2, 2.0, 2.8], **FAT},
        {},
    ),
    "ivim_segmented": lambda: (
        turned(0.1 * decays(B, 0.02) + 0.9 * decays(B, 1e-3)),
        {"b_values": B},
        {},
    ),
    "tofts_linear": lambda: (noisy(), {"time": TIME, "aif": AIF}, {}),
    "gamma_variate_fit": lambda: (noisy(), {"time": TIME}, {}),
    "dsc_svd": lambda: (noisy(), {"time": TIME, "aif": AIF}, {}),
    "amares": lambda: (FID, {"initial": [[38.0, 6.0]]}, {"dt": 1e-3}),
    "b1_dam": lambda: (
        turned(np.stack([np.sin(RAMP), np.sin(2 * RAMP)])),
        {},
        {"flip_angle": 57.0, **SIGMA},
    ),
    "b1_afi": lambda: (
        turned(np.stack([1 + 0 * RAMP, 0.7 * RAMP])),
        {},
        {"flip_angle": 60.0, "tr1": 20.0, "tr2": 100.0, **SIGMA},
    ),
    "t1_mp2rage": lambda: (np.stack([-0.5 * RAMP, 0 * RAMP + 1]), {}, MP2RAGE | SIGMA),
    "despot2": lambda: (
        turned(np.stack([bssfp(a) for a in (15.0, 30.0, 50.0, 70.0)])),
        {"flip_angle": [15.0, 30.0, 50.0, 70.0], "t1": 900 * RAMP},
        {"tr": 5.0, **SIGMA},
    ),
    "dixon_two_point": lambda: (
        echoes([1.2, 2.4], shares=(1.0, 0.4)),
        {"te": [1.2, 2.4], **FAT},
        SIGMA,
    ),
    "b1_bloch_siegert": lambda: (
        coils(np.exp(1j * np.stack([RAMP, 0 * RAMP]))),
        {},
        {"k_bs": 74.0, "b1_nominal": 0.1, **SIGMA},
    ),
    "bssfp_planet": lambda: (
        cycled(),
        {"phase_cycle": CYCLES},
        {"tr": 8.0, "flip_angle": 30.0, **SIGMA},
    ),
}
CALLS["ivim_lm"], CALLS["t1_vfa_lm"] = CALLS["ivim_segmented"], CALLS["t1_vfa"]
CALLS["tofts_lm"], CALLS["mrf_match_svd"] = CALLS["tofts_linear"], CALLS["mrf_match"]
CALLS["bssfp_oracle"] = CALLS["bssfp_planet"]
EXTRA = {"mrf_match_svd": {"rank": 8}}


def call(name):
    if META[name]["family"] == "field":
        x, kw = any_call(name)
        x = x - 0.5 * x.real.max()  # a field has both signs
        if name.startswith("unwrap"):
            x = torch.polar(torch.ones_like(x.real), 10 * x.real)
        return x, kw
    x, arrays, kw = CALLS[name]()
    tensors = {
        k: torch.tensor(
            np.asarray(v), dtype=torch.complex64 if np.iscomplexobj(v) else torch.float32
        )
        for k, v in arrays.items()
    }
    x = torch.from_numpy(np.ascontiguousarray(x, np.complex64))
    return x, kw | EXTRA.get(name, {}) | ({"arrays": tensors} if arrays else {})


def moved(name, x, y, kw):
    """The largest change of an output from ``x`` to ``y``, over its peak; a voxel that turns NaN
    counts as 1."""
    a, b = (solvers.solve(name, v, **kw).outputs for v in (x, y))
    out = []
    for key, u in a.items():
        assert not u.isnan().all(), f"{name}: {key} of the test's own data is all NaN"
        v, flips = b[key], (u.isnan() != b[key].isnan()).any()
        apart = (u.nan_to_num() - v.nan_to_num()).abs().max()
        out.append(1.0 if flips else float(apart / u.abs().nan_to_num().max().clamp(min=1e-30)))
    return max(out)


def test_every_row_states_its_need():
    for name, m in META.items():
        assert m["needs_phase"] in ("none", "sign", "complex", "as_model"), name
        assert m["input_domain"] != "kspace" or m["needs_phase"] == "complex", name
        for key, value in [m["magnitude_when"]] if m["magnitude_when"] else []:
            assert value in m["parameters"][key]["choices"], name
    assert META["t1_mp2rage"]["needs_phase"] == META["t1_ir"]["needs_phase"] == "sign"
    assert [n for n, m in META.items() if m["magnitude_when"]] == ["t1_ir"]


@pytest.mark.parametrize("name", IMAGES)
def test_magnitudes_give_the_answer_only_where_the_row_says(name):
    x, kw = call(name)
    change = moved(name, x, x.abs().to(x.dtype), kw)
    print(f"{name}: {META[name]['needs_phase']}, magnitudes move it by {change:.2g}")
    if name == "mppca":  # an image filter: it keeps the phase it is given
        return
    if META[name]["needs_phase"] == "none":
        assert change < 2e-4
    else:
        assert change > 0.05


def test_t1_ir_takes_magnitudes_when_told():
    x, kw = call("t1_ir")
    key, value = META["t1_ir"]["magnitude_when"]
    t1 = solvers.solve("t1_ir", x.abs().to(x.dtype), **kw | {key: value}).outputs["t1"]
    np.testing.assert_allclose(t1.numpy(), 900 / RAMP, rtol=1e-3)
