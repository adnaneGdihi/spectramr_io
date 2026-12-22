"""D64 ``gfactor_noise`` and D65 ``pi_residual_aliasing`` against the torch owners' outputs, frozen
in ``degrade_retired_golden.npz`` (``gen_degrade_retired_golden.py``).

The owner's draws (``csm``, ``noise``, ``eps`` seeds of ``derive_axis_seed``) are stored there
and injected, so both sides see the same maps, noise and ``eps`` fields.
What differs is arithmetic, and it is bounded, not bitwise:

- the coil maps: ``exp``/``sin``/``cos`` in libm against torch's SLEEF, an ulp or two of a map,
  inside the bounds below (the maps enter only through ``g`` and the unfoldings);
- the solve: the owner runs complex64 LAPACK on ``A_l = E^H Psi^-1 E + 1e-6 mean(diag) I``; native
  solves in float64 and rounds once, so the owner carries the float32 rounding times the
  condition of ``A_l``. The g-factor path is bounded by ``G_RTOL`` of the noise term. The D65
  residual is a difference of two unfoldings of size ``eps``, so the owner's float32 error is
  magnified by ``1 / (0.2 theta)``; ``PI_RTOL`` is of the residual term.

At theta = 0 both return ``x``: bitwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
#: Measured on the cases below: g 1.8e-6, residual 8.0e-5 (r4 with covariance: 1.8e-6 and 3.9e-5);
#: the bounds are about five times the measure, the float32 solve error of a well-separated array.
G_RTOL = 1e-5
PI_RTOL = 5e-4
SEED = 20261207
THETAS = (0.0, 0.37, 1.0)
GOLDEN = Path(__file__).parent / "goldens" / "degrade_retired_golden.npz"


def image(b, c, h, w, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=(b, c, h, w)) + 1j * r.normal(size=(b, c, h, w))
    return (z * (1 + np.abs(r.normal(size=(b, 1, h, w))))).astype(np.complex64)


def cov(c, seed=5):
    a = np.random.default_rng(seed).normal(size=(c, c))
    return a @ a.T / c + np.eye(c)


def run(axis, x, theta, *, opts=None, inputs=None, draws=None, seed=1, threads=None):
    out = np.empty_like(x)
    native.degrade_into(
        "physics_registry",
        axis,
        x,
        out,
        theta,
        seed,
        options=opts,
        inputs={"voxel_mm": None} | (inputs or {}),
        draws=draws,
        threads=threads,
    )
    return out


def frozen(key):
    with np.load(GOLDEN) as z:
        return z[key]


def draws_of(axis, name):
    prefix = f"draw__{axis}__{name}__"
    with np.load(GOLDEN) as z:
        return {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}


CASES = {
    "default": {"shape": (2, 4, 16, 12)},
    "padded_rows": {"shape": (2, 4, 15, 12), "accel": (2, 1)},
    "r3": {"shape": (2, 6, 18, 10), "accel": (3, 1)},
    "r4_covariance": {"shape": (1, 8, 16, 8), "accel": (4, 1), "covariance": True},
    "given_maps": {"shape": (2, 4, 16, 12), "maps": True},
    "r1": {"shape": (1, 3, 8, 8), "accel": (1, 1)},
    "voxel": {"shape": (2, 4, 16, 12), "voxel": (3.0, 1.5, 2.0)},
}


def kwargs_of(case, axis, c, csm=None):
    opts, inputs = {}, {}
    if "accel" in case:
        opts["acceleration"] = list(case["accel"])
    if "voxel" in case:
        inputs["voxel_mm"] = list(case["voxel"])
    if case.get("covariance"):
        inputs["coil_covariance"] = cov(c)
    if case.get("maps"):
        inputs["coil_maps"] = csm
    if axis == "gfactor_noise" and not case.get("maps"):
        opts["n_coils"] = c
    return opts, inputs


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("theta", THETAS[1:])
@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
def test_matches_the_owner_given_its_draws(axis, theta, name):
    case = CASES[name]
    x = image(*case["shape"])
    csm = frozen(f"maps__{name}") if "maps" in case else None
    opts, inputs = kwargs_of(case, axis, x.shape[1], csm)
    got = run(axis, x, theta, opts=opts, inputs=inputs, draws=draws_of(axis, name))
    want = frozen(f"out__{axis}__{name}__{theta}")
    term = np.abs(want - x).max()
    err = np.abs(got - want).max() / term
    print(f"{axis} {name} theta={theta}: term {term:.3e} rel err {err:.3e}")
    assert term > 0
    assert err <= (G_RTOL if axis == "gfactor_noise" else PI_RTOL)


@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
def test_theta_zero_is_the_input_bitwise(axis):
    x = image(*CASES["default"]["shape"])
    got = run(axis, x, 0.0, draws=draws_of(axis, "default"))
    assert got.tobytes() == x.tobytes() == frozen(f"out__{axis}__default__0.0").tobytes()


@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
def test_native_draws_are_thread_independent_and_the_term_scales_with_theta(axis):
    x = image(3, 4, 32, 16)
    a = run(axis, x, 0.5, threads=1)
    assert a.tobytes() == run(axis, x, 0.5, threads=4).tobytes()
    assert not np.array_equal(a, x)
    if axis == "gfactor_noise":  # sigma is linear in theta and the draws do not depend on it
        t1, t2 = run(axis, x, 1.0) - x, a - x
        assert np.allclose(t1, 2 * t2, rtol=2e-5, atol=1e-6 * np.abs(t1).max())


def test_real_input_returns_the_magnitude_and_errors_are_named():
    x = np.abs(image(1, 4, 16, 12)).astype(np.float32)
    out = run("gfactor_noise", x, 0.5)
    assert out.dtype == np.float32 and (out >= 0).all()
    xc = image(2, 4, 16, 12)
    with pytest.raises(ValueError, match="needs a master seed"):
        native.degrade_into("physics_registry", "gfactor_noise", xc, np.empty_like(xc), 0.5, None,
                            inputs={"voxel_mm": None})
    with pytest.raises(TypeError, match="unexpected keyword"):
        run("pi_residual_aliasing", xc, 0.5, opts={"n_coils": 4})
    with pytest.raises(ValueError, match="whole number"):
        run("gfactor_noise", xc, 0.5, opts={"acceleration": [2.5, 1]})
    with pytest.raises(ValueError, match="requires input multicoil"):
        run("pi_residual_aliasing", np.ascontiguousarray(xc[:, :1]), 0.5)
    with pytest.raises(ValueError, match="voxel_mm"):
        native.degrade_into("physics_registry", "pi_residual_aliasing", xc, np.empty_like(xc), 0.5, 1)
