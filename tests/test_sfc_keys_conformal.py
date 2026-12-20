"""`SfcKeysCore` conformal_jacobian producer: `|Phi'(z)|` of gan_mri's `radial_riemann_map` and
`disk_to_disk` on the k-space grid `z = (x_j + i y_i) / sqrt 2` (`x, y = torch.linspace(-1, 1, W|H)`), derived here by
forward-mode autodiff of the Python maps; shapes, dtypes, devices, the `J >= dc_alpha / 2` bound,
every refusal, and planted wrong formulas (`|Phi'|^2`, swapped axes) that must fail."""

from __future__ import annotations

import pickle

import pytest
import torch
from _sfc_keys_support import CONFORMAL, clone

native = pytest.importorskip("spectramr_io")
geo = pytest.importorskip("spectramr.infrastructure.physics.conformal_geometry")

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    ),
]
SHAPES = [(2, 3, 5, 7), (1, 1, 8, 8), (3, 2, 7, 4), (1, 1, 1, 5), (2, 1, 5, 1)]
MOBIUS = {
    "conformal_mobius_alpha_re": 0.3,
    "conformal_mobius_alpha_im": -0.2,
    "conformal_mobius_theta": 0.7,
}


def stage(**kw):
    kw.setdefault("dc_alpha", 0.01)
    return native.SfcKeysCore(conformal_jacobian=True, **kw)


def reference(map_fn, h, w, dtype, square=False, inside=True):
    """`|Phi'|` over the grid by forward-mode autodiff of `map_fn` (holomorphic: d/dx = Phi')."""
    r2 = 2**0.5 if inside else 1.0  # the square sits inside the unit disk: z = (x + iy) / sqrt 2
    x = (torch.linspace(-1, 1, w, dtype=dtype) / r2).expand(h, w).contiguous()
    y = (torch.linspace(-1, 1, h, dtype=dtype) / r2)[:, None].expand(h, w).contiguous()
    _, d = torch.func.jvp(lambda t: map_fn(torch.complex(t, y)), (x,), (torch.ones_like(x),))
    return d.abs() ** (2 if square else 1)


def radial(r):
    return lambda z: geo.radial_riemann_map(z, radius=r)


def mobius(z):
    return geo.disk_to_disk(z, alpha=0.3 - 0.2j, theta=0.7)


def run(core, shape, dtype, device):
    s = {"input": torch.zeros(shape, dtype=dtype, device=device)}
    return core(s)["conformal_jacobian"]


def close(got, want, rtol):
    return got.shape == want.shape and torch.allclose(
        got.cpu().double(), want.double(), rtol=rtol, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("which", ["radial", "mobius"])
def test_j_matches_the_python_maps_derivative_magnitude(which, shape, dtype, device):
    b, _, h, w = shape
    core = (
        stage(conformal_map="radial", conformal_radius=0.8)
        if which == "radial"
        else stage(conformal_map="mobius", **MOBIUS)
    )
    fn = radial(0.8) if which == "radial" else mobius
    out = run(core, shape, dtype, device)
    real = torch.empty((), dtype=dtype).real.dtype
    assert (out.dtype, tuple(out.shape), out.device.type) == (real, (b, 1, h, w), device)
    assert not out.requires_grad
    want = reference(fn, h, w, torch.float64).expand(b, 1, h, w)
    assert close(out, want, 2e-6 if real == torch.float32 else 1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_planted_wrong_formulas_are_rejected(device):
    got = run(stage(conformal_map="mobius", **MOBIUS), (1, 1, 5, 7), torch.float64, device)
    assert close(got, reference(mobius, 5, 7, torch.float64).expand(1, 1, 5, 7), 1e-12)
    assert not close(
        got, reference(mobius, 5, 7, torch.float64, square=True).expand(1, 1, 5, 7), 1e-6
    )
    unscaled = reference(mobius, 5, 7, torch.float64, inside=False).expand(1, 1, 5, 7)
    assert not close(got, unscaled, 1e-6), "the grid without 1/sqrt 2 must fail"
    swapped = reference(mobius, 7, 5, torch.float64).transpose(-1, -2).expand(1, 1, 5, 7)
    assert not close(got, swapped, 1e-6), "swapped H and W axes must fail"


def test_refusals_and_the_unchanged_paths():
    ref = {"input": torch.zeros(1, 1, 4, 4)}
    with pytest.raises(ValueError, match="_conformal_jacobian_override"):
        native.SfcKeysCore(conformal_jacobian=True)(clone(ref))
    over = dict(ref, _conformal_jacobian_override=torch.zeros(1))
    assert (
        stage(conformal_map="radial", dc_alpha=1.0)(clone(over))["conformal_jacobian"].item() == 0.0
    )
    kept = dict(ref, conformal_jacobian=torch.full((1,), 7.0))
    assert (
        stage(conformal_map="radial", dc_alpha=1.0)(clone(kept))["conformal_jacobian"].item() == 7.0
    )
    bad = [
        ({"conformal_map": "spiral"}, ValueError, "spiral"),
        ({"conformal_map": "radial", "dc_alpha": None}, ValueError, "dc_alpha"),
        ({"conformal_map": "radial", "dc_alpha": 0.0}, ValueError, "dc_alpha"),
        ({"conformal_map": "radial", "dc_alpha": -1.0}, ValueError, "dc_alpha"),
        ({"conformal_map": "radial", "conformal_radius": 0.0}, ValueError, "conformal_radius"),
        (
            {"conformal_map": "radial", "conformal_mobius_theta": 0.1},
            ValueError,
            "conformal_mobius_theta",
        ),
        ({"conformal_map": "mobius", "conformal_radius": 2.0}, ValueError, "conformal_radius"),
        ({"conformal_map": "mobius", "conformal_mobius_alpha_re": 1.0}, ValueError, r"\|alpha\| < 1"),
        (
            {
                "conformal_map": "mobius", "conformal_mobius_alpha_re": 0.6, "conformal_mobius_alpha_im": 0.8
            },
            ValueError,
            r"\|alpha\| < 1",
        ),
        ({"conformal_map": "mobius", "conformal_mobius_theta": float("inf")}, ValueError, "theta"),
        ({"conformal_map": 3}, TypeError, "conformal_map"),
        ({"conformal_map": "radial", "dc_alpha": "1"}, TypeError, "dc_alpha"),
    ]
    for kw, exc, msg in bad:
        with pytest.raises(exc, match=msg):
            stage(**{"dc_alpha": 0.01, **kw})
    with pytest.raises(ValueError, match="needs conformal_map"):
        stage(dc_alpha=1.0)
    with pytest.raises(ValueError, match="conformal_jacobian: true"):
        native.SfcKeysCore(conformal_map="radial", dc_alpha=1.0)
    with pytest.raises(ValueError, match="needs a tensor"):
        stage(conformal_map="radial", dc_alpha=1.0)({"scanner": "x"})


@pytest.mark.parametrize("device", DEVICES)
def test_the_bound_and_finiteness_are_enforced_on_produced_maps(device):
    def go(core, dtype=torch.float32):
        return run(core, (1, 1, 4, 4), dtype, device)

    with pytest.raises(ValueError, match="minimum 0.25"):
        go(stage(conformal_map="radial", conformal_radius=4.0, dc_alpha=1.0))
    assert go(stage(conformal_map="radial", conformal_radius=2.0, dc_alpha=1.0)).min().item() == 0.5
    near = {"conformal_mobius_alpha_re": 0.999, "conformal_mobius_alpha_im": 0.0}
    out = run(
        stage(conformal_map="mobius", dc_alpha=1e-4, **near), (1, 1, 5, 7), torch.float32, device
    )
    assert torch.isfinite(out).all(), "|a| near 1 has its pole outside the disk"
    with pytest.raises(ValueError, match="not finite"):
        go(stage(conformal_map="radial", conformal_radius=1e-310, dc_alpha=1.0))
    with pytest.raises(NotImplementedError, match="float16"):
        go(stage(conformal_map="radial"), torch.float16)


@pytest.mark.parametrize("which", ["radial", "mobius"])
def test_the_options_are_stamped_and_pickle(which):
    kw = {"conformal_map": which, "dc_alpha": 0.5}
    kw |= {"conformal_radius": 2.0} if which == "radial" else MOBIUS
    core = stage(**kw)
    got = core.options()
    assert {k: got[k] for k in CONFORMAL if got[k] is not None} == kw
    assert got["conformal_jacobian"] is True
    again = pickle.loads(pickle.dumps(core))
    assert again.options() == got
    ref = {"input": torch.zeros(1, 1, 3, 5)}
    assert torch.equal(
        again(clone(ref))["conformal_jacobian"], core(clone(ref))["conformal_jacobian"]
    )
    assert stage(conformal_map="radial", dc_alpha=1.0).options()["conformal_radius"] == 1.0
