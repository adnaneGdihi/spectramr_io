"""D64 ``gfactor_noise`` and D65 ``pi_residual_aliasing`` against the live Python owners.

The owner's draws are regenerated from its own generators (``csm``, ``noise``, ``eps`` seeds of
``derive_axis_seed``) and injected, so both sides see the same maps, noise and ``eps`` fields.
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

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
torch = pytest.importorskip("torch")
from spectramr.infrastructure.physics.degradations._common import (  # noqa: E402
    _generator,
    derive_axis_seed,
)
from spectramr.infrastructure.physics.degradations.catalogue.recon_sense import (  # noqa: E402
    gfactor_noise_2d,
    pi_residual_2d,
)
from spectramr.infrastructure.physics.degradations.catalogue.sense_core import (  # noqa: E402
    seeded_smooth_csm,
)
from spectramr.infrastructure.physics.per_sample_rng import (  # noqa: E402
    per_sample_normal_pair,
    per_sample_rand,
)

#: Measured on the cases below: g 1.8e-6, residual 8.0e-5 (r4 with covariance: 1.8e-6 and 3.9e-5);
#: the bounds are about five times the measure, the float32 solve error of a well-separated array.
G_RTOL = 1e-5
PI_RTOL = 5e-4
CPU = torch.device("cpu")
SEED = 20261207


def image(b, c, h, w, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=(b, c, h, w)) + 1j * r.normal(size=(b, c, h, w))
    return (z * (1 + np.abs(r.normal(size=(b, 1, h, w))))).astype(np.complex64)


def maps(c, h, w, seed=3):
    csm = seeded_smooth_csm(1, c, (1, h, w), None, generator=_generator(CPU, seed), device=CPU)
    return csm[:, :, 0].numpy()


def cov(c, seed=5):
    a = np.random.default_rng(seed).normal(size=(c, c))
    return a @ a.T / c + np.eye(c)


def draws_for(axis, x, c_maps, given_maps):
    b, c, h, w = x.shape
    d = {}
    if not given_maps:
        gen = _generator(CPU, derive_axis_seed(SEED, "csm"))
        d["csm"] = per_sample_rand(b, c_maps, 8, generator=gen, device=CPU).numpy()
    if axis == "gfactor_noise":
        gen = _generator(CPU, derive_axis_seed(SEED, "noise"))
        re, im = per_sample_normal_pair(b, c, 1, h, w, generator=gen, device=CPU)
        d["re"], d["im"] = re.numpy(), im.numpy()
    else:
        gen = _generator(CPU, derive_axis_seed(SEED, "eps"))
        d["eps"] = per_sample_rand(b * c, 4, 4, generator=gen, device=CPU).numpy()
    return d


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


def owner(axis, x, theta, **kw):
    fn = {"gfactor_noise": gfactor_noise_2d, "pi_residual_aliasing": pi_residual_2d}[axis]
    return fn(torch.from_numpy(x), theta, SEED, **kw).numpy()


CASES = {
    "default": dict(shape=(2, 4, 16, 12)),
    "padded_rows": dict(shape=(2, 4, 15, 12), accel=(2, 1)),
    "r3": dict(shape=(2, 6, 18, 10), accel=(3, 1)),
    "r4_covariance": dict(shape=(1, 8, 16, 8), accel=(4, 1), covariance=True),
    "given_maps": dict(shape=(2, 4, 16, 12), maps=True),
    "r1": dict(shape=(1, 3, 8, 8), accel=(1, 1)),
    "voxel": dict(shape=(2, 4, 16, 12), voxel=(3.0, 1.5, 2.0)),
}


def kwargs_of(case, axis, c):
    x_shape = case["shape"]
    opts, owner_kw, inputs = {}, {}, {}
    if "accel" in case:
        opts["acceleration"] = list(case["accel"])
        owner_kw["acceleration"] = tuple(float(v) for v in case["accel"])
    if "voxel" in case:
        inputs["voxel_mm"] = list(case["voxel"])
        owner_kw["voxel_mm"] = case["voxel"]
    if case.get("covariance"):
        inputs["coil_covariance"] = cov(c)
        owner_kw["coil_covariance"] = cov(c)
    if case.get("maps"):
        m = maps(c, x_shape[2], x_shape[3])
        inputs["coil_maps"] = m
        owner_kw["coil_maps"] = torch.from_numpy(m)
    if axis == "gfactor_noise" and not case.get("maps"):
        opts["n_coils"] = c
        owner_kw["n_coils"] = c
    return opts, owner_kw, inputs


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("theta", [0.37, 1.0])
@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
def test_matches_the_owner_given_its_draws(axis, theta, name):
    case = CASES[name]
    x = image(*case["shape"])
    c = x.shape[1]
    opts, owner_kw, inputs = kwargs_of(case, axis, c)
    got = run(axis, x, theta, opts=opts, inputs=inputs, draws=draws_for(axis, x, c, "maps" in case))
    want = owner(axis, x, theta, **owner_kw)
    term = np.abs(want - x).max()
    err = np.abs(got - want).max() / term
    print(f"{axis} {name} theta={theta}: term {term:.3e} rel err {err:.3e}")
    assert term > 0
    assert err <= (G_RTOL if axis == "gfactor_noise" else PI_RTOL)


@pytest.mark.parametrize("axis", ["gfactor_noise", "pi_residual_aliasing"])
def test_theta_zero_is_the_input_bitwise(axis):
    x = image(2, 4, 16, 12)
    d = draws_for(axis, x, 4, False)
    got = run(axis, x, 0.0, draws=d)
    assert got.tobytes() == x.tobytes() == owner(axis, x, 0.0, **({"n_coils": 4} if axis == "gfactor_noise" else {})).tobytes()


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
