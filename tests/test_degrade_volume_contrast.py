"""The transmit, contrast and parallel-imaging volume axes against frozen outputs of the owner's
torch functions (``goldens/gen_degrade_volume_contrast_golden.py``) given the owner's draws,
against the 2-D kernels on a one-slice stack, and their refusals."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from _volume_contrast_cases import (
    CASES,
    COMPLEX,
    GEOMS,
    GOLDEN,
    KEEP_REAL,
    arguments,
    case_id,
    relmax,
)

SHAPE = (2, 2, 3, 12, 10)
# Measured worst: 8.8e-7 for the float32 fields, 2.9e-7 (g-factor noise) and 6.5e-6 (residual)
# against the owner in complex128.
RTOL = dict.fromkeys(KEEP_REAL, 2e-6) | {
    "sar_limited_flip": 2e-6,
    "gfactor_noise": 1e-6,
    "pi_residual_aliasing": 2e-5,
}
QMAPS = {
    "qmaps.t1": np.full((1, 1, *SHAPE[2:]), 900.0, np.float32),
    "qmaps.t2": np.full((1, 1, *SHAPE[2:]), 80.0, np.float32),
    "qmaps.pd": np.ones((1, 1, *SHAPE[2:]), np.float32),
}
NEEDS = {
    "imperfect_inversion": ({"ti_ms": 150.0}, ("qmaps.t1", "qmaps.pd")),
    "field_contrast": (None, ("qmaps.t1", "qmaps.t2")),
}


def _x(shape=SHAPE):
    rng = np.random.default_rng(3)
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z[..., 3:8, 3:8] += 4.0
    return z.astype(np.complex64)


def _run(axis, x, theta, geom="vol", options=None, inputs=None, draws=None, seed=5):
    out = np.empty_like(x)
    geom = GEOMS[geom] if isinstance(geom, str) else geom
    nat.degrade_volume_into(axis, x, out, theta, seed, geom, options, draws, inputs)
    return out


def _needs(axis):
    options, names = NEEDS.get(axis, (None, ()))
    return {"options": options, "inputs": {n: QMAPS[n] for n in names} or None}


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_matches_the_owner_given_its_draws(case):
    x, options, inputs, draws, want = arguments(case)
    got = _run(case["axis"], x, case["theta"], case["mode"], options, inputs, draws)
    assert np.isrealobj(got) == np.isrealobj(x)
    if case["theta"] == 0.0 and case["axis"] == "sar_limited_flip":
        np.testing.assert_array_equal(got, want.real if np.isrealobj(x) else want)
        return
    if np.isrealobj(x) and case["axis"] in COMPLEX:
        want = np.abs(want)
    if case["theta"] == 0.0:
        np.testing.assert_array_equal(got, want)
        return
    exact = f"{case['key']}|y64"
    if exact not in GOLDEN.files:
        assert relmax(got, want) <= RTOL[case["axis"]]
        return
    # The owner solves in complex64: held to the same function in complex128, and to the owner
    # itself within the owner's own distance from it.
    wide = np.abs(GOLDEN[exact]) if np.isrealobj(x) else GOLDEN[exact]
    assert relmax(got, wide) <= RTOL[case["axis"]]
    assert relmax(got, want) <= 1.5 * relmax(want, wide) + RTOL[case["axis"]]


def test_the_golden_covers_every_axis_mode_and_dtype():
    seen = {(c["axis"], c["mode"], c["src"]) for c in CASES}
    assert seen == {(a, m, s) for a in KEEP_REAL | COMPLEX for m in GEOMS for s in ("x", "r")}
    assert {c["sid"] for c in CASES} == {"a", "odd", "one", "four"}


@pytest.mark.parametrize("axis", sorted(KEEP_REAL | COMPLEX))
def test_theta_zero_returns_the_input(axis):
    x = _x()
    np.testing.assert_array_equal(_run(axis, x, 0.0, **_needs(axis)), x)
    r = x.real.copy()
    # sar_limited_flip is the slice call on the folded stack, whose identity is the input itself.
    want = r if axis in KEEP_REAL | {"sar_limited_flip"} else np.abs(r)
    np.testing.assert_array_equal(_run(axis, r, 0.0, **_needs(axis)), want)


@pytest.mark.parametrize("axis", sorted(KEEP_REAL | COMPLEX))
def test_a_one_slice_stack_is_the_slice_call_with_native_draws(axis):
    x = _x((2, 2, 1, 12, 10))
    need = _needs(axis)
    if need["inputs"]:
        need["inputs"] = {n: v[:, :, :1].copy() for n, v in need["inputs"].items()}
    flat = {n: v[:, :, 0].copy() for n, v in (need["inputs"] or {}).items()}
    if axis != "field_contrast":
        flat["voxel_mm"] = np.array(GEOMS["ms"]["voxel_mm"])
    want = np.empty_like(x[:, :, 0])
    nat.degrade_into(
        "physics_registry", axis, x[:, :, 0].copy(), want, 0.7, 5,
        options=need["options"], inputs=flat,
    )  # fmt: skip
    got = _run(axis, x, 0.7, "ms", **need)[:, :, 0]
    # A slice has no D: the 2-D field axes differ from the volume's only through D's half-extent.
    assert relmax(got, want) <= 1e-5


@pytest.mark.parametrize(
    "axis", ["b1_transmit", "imperfect_fat_sat", "gfactor_noise", "pi_residual_aliasing"]
)
def test_native_draws_are_seeded_by_the_call(axis):
    x = _x()
    a = _run(axis, x, 1.0)
    np.testing.assert_array_equal(a, _run(axis, x, 1.0))
    assert not np.array_equal(a, _run(axis, x, 1.0, seed=6))
    assert not np.array_equal(a, x)


@pytest.mark.parametrize("axis", sorted(KEEP_REAL | COMPLEX))
def test_the_result_does_not_depend_on_the_thread_count(axis):
    shape = (1, 2, 4, 48, 40)
    x = _x(shape)
    need = _needs(axis)
    if need["inputs"]:
        need["inputs"] = {
            n: np.broadcast_to(v[:, :, :1, :1, :1], (1, 1, *shape[2:])).copy()
            for n, v in need["inputs"].items()
        }
    outs = []
    for threads in (1, 4):
        out = np.empty_like(x)
        nat.degrade_volume_into(
            axis, x, out, 0.8, 5, GEOMS["vol"], need["options"], None, need["inputs"],
            threads=threads,
        )  # fmt: skip
        outs.append(out)
    np.testing.assert_array_equal(*outs)


MAP = np.ones((3, 3, 3), np.float32)


@pytest.mark.parametrize(
    ("axis", "options", "inputs", "match"),
    [
        ("b1_transmit", {"sequence": "epi"}, None, "epi"),
        ("b1_transmit", None, {"kappa_map": MAP}, "kappa_map"),
        ("dielectric_b1", {"b0_T": 0.0}, None, "b0_T and eps_r must be positive"),
        ("imperfect_fat_sat", {"band_hz": 0.0}, None, "band_hz must be positive"),
        ("imperfect_fat_sat", {"fat_fraction": 1.5}, None, r"fat_fraction must be in \[0, 1\]"),
        ("imperfect_inversion", {"ti_ms": 150.0}, None, "requires input qmaps"),
        ("field_contrast", None, None, "qmaps"),
        ("sar_limited_flip", {"etl": 0}, None, "etl must be a positive integer"),
        ("gfactor_noise", {"sigma_max": -1.0}, None, "sigma_max must be >= 0"),
        ("gfactor_noise", {"acceleration": (1.5, 1)}, None, "whole number >= 1"),
        ("gfactor_noise", {"acceleration": (3, 3)}, None, "needs at least 9 coils; got 8"),
        ("gfactor_noise", {"caipi_shift": -1}, None, "caipi_shift must be an integer >= 0"),
        ("gfactor_noise", {"acceleration": (4, 2), "caipi_shift": 1}, None, "divisible by R_z"),
        ("pi_residual_aliasing", {"eps_max": -1.0}, None, "eps_max must be >= 0"),
        ("pi_residual_aliasing", {"acceleration": (2, 2)}, None, "needs at least 4 coils; got 2"),
        (
            "pi_residual_aliasing",
            None,
            {"coil_maps": np.ones((1, 2, 12, 10), np.complex64)},
            r"coil_maps must be \(1\|B, 2, \[3,\] 12, 10\)",
        ),
    ],
)
def test_refusals_are_the_owners(axis, options, inputs, match):
    if inputs is None and axis == "field_contrast":
        inputs = {"qmaps.t1": np.ones((1, 1, 12, 10), np.float32), "qmaps.t2": QMAPS["qmaps.t2"]}
    with pytest.raises(ValueError, match=match):
        _run(axis, _x(), 0.5, "vol", options, inputs)


def test_pi_residual_refuses_a_single_coil_image():
    with pytest.raises(ValueError, match="multicoil|multi-coil|coil"):
        _run("pi_residual_aliasing", _x((1, 1, 3, 12, 10)), 0.5)


def test_a_singular_solve_is_refused():
    maps = {"coil_maps": np.ones((1, 2, *SHAPE[2:]), np.complex64)}
    cov = np.zeros((2, 2))
    with pytest.raises(ValueError, match="singular"):
        _run("gfactor_noise", _x(), 0.5, inputs=maps | {"coil_covariance": cov})
