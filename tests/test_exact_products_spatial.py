"""The guard of the products of positions, warps, splines, fibres and derivatives, and what they would lose:
:class:`Tf32` rounds the factors of an unguarded product as an Ampere card does."""

import contextlib
import importlib

import numpy as np
import pytest
import torch
from _spatial_phantom import affine, grid, turn
from spectramr_io import cleanup, elastography, exact_gradient
from spectramr_io.diffusion.peaks import peaks_run
from spectramr_io.diffusion.tracking import track_fod_run
from spectramr_io.spatial import Grid, deformable, normalise, resample_to, sampling
from test_exact_products import DEVICES, KERNELS, Spy, missed, training  # noqa: F401
from torch.utils._python_dispatch import TorchDispatchMode

# The package has a function named like the module.
register = importlib.import_module("spectramr_io.spatial.register")
brain = importlib.import_module("spectramr_io.spatial.brain")

MODULES = (
    *(
        f"spatial/{n}.py"
        for n in ("brain", "deformable", "normalise", "register", "sampling", "similarity")
    ),
    *(f"cleanup/{n}.py" for n in ("bspline", "deface", "susceptibility")),
    *(f"diffusion/{n}.py" for n in ("peaks", "tracking")),
    "elastography.py",
)
MOVE = affine(turn((0.1, -0.05, 0.2)), (3.0, -2.0, 5.0))


class Tf32(TorchDispatchMode):
    """While ``allow_tf32`` is set, the float32 factors of a matrix product have 10 bits after the
    point of their mantissa. Rounding to the nearest is an assumption."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket.__name__ in KERNELS and torch.backends.cuda.matmul.allow_tf32:
            args = [self.rounded(a) if isinstance(a, torch.Tensor) else a for a in args]
        return func(*args, **(kwargs or {}))

    def rounded(self, a):
        if a.dtype != torch.float32:
            return a
        part, power = torch.frexp(a)  # part in [0.5, 1): 11 bits with the leading one
        return torch.ldexp((part * 2**11).round() / 2**11, power)


def blob(device, n=24):
    at = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n, device=device)] * 3, indexing="ij"))
    r = at.square().sum(0)
    return torch.exp(-3 * r) + 0.3 * torch.exp(-20 * (at - 0.3).square().sum(0))


def scenes(device):
    x, at = blob(device), grid((24, 24, 24), (6.0, 6.0, 6.0))
    d = 2 * torch.stack([x, -x, x])
    register.register(
        x, at, resample_to(x, at, at, MOVE), at, levels=(register.Level(12.0, 500, 3, 6.0),)
    )
    deformable.register_deformable(x, at, x.roll(1, 0), at, iterations=(1, 1))
    normalise._inverse(MOVE, d, at, at)
    brain._filled_surface(30 + 20 * torch.eye(4, 3, device=device), torch.tensor(
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], device=device), 6.0, (24, 24, 24))  # fmt: skip
    cleanup.deface(x, at, brain=x > 0.5)
    cleanup.estimate_susceptibility(x, x.roll(1, 1), axis=1)
    fod = torch.zeros(15, 6, 6, 6, device=device)
    fod[0], fod[3] = 1.0, 0.5
    peaks_run(fod, count=2, relative=0.1, separation=25.0)
    fine = Grid((6, 6, 6), np.diag([2.0, 2.0, 2.0, 1.0]))
    track_fod_run(
        fod, torch.full((8, 3), 2.5, device=device), grid=fine, mask=None, step=None, min_length=0.0,
        max_length=10.0, max_angle=45.0, cutoff=0.1, seed=1,
    )  # fmt: skip
    elastography.curl(d, (2.0, 2.0, 2.0))


@pytest.mark.parametrize("training", DEVICES, indirect=True)
def test_the_guard_is_active_at_every_place(training):  # noqa: F811
    with Spy(MODULES) as spy:
        scenes(training)
    assert not [place for place, exact in spy.seen.items() if place[0] and not exact]
    assert not missed(spy.seen, MODULES)


def gradients(device):
    x, at = blob(device), grid((24, 24, 24), (6.0, 6.0, 6.0))
    warp = (2 * torch.stack([x, -x, x])).requires_grad_()
    out = {
        "resample": resample_to(x, at, at, MOVE, displacement=warp).square().sum(),
        "jacobian": (deformable.jacobian(warp, at) - 1).square().sum(),
        "curl": elastography.curl(warp, (2.0, 2.0, 2.0)).square().sum(),
    }
    return {name: torch.autograd.grad(value, warp)[0] for name, value in out.items()}


@pytest.mark.parametrize("training", DEVICES, indirect=True)
def test_the_products_of_a_gradient_are_exact_too(training, monkeypatch):  # noqa: F811
    with Tf32(), Spy(MODULES) as spy:
        got = gradients(training)
    assert spy.seen and all(spy.seen.values())
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.autocast(training, enabled=False):
        want = gradients(training)
    assert all(torch.equal(got[name], want[name]) for name in want)
    for module in (sampling, register, deformable, elastography):
        monkeypatch.setattr(module, "exactly", lambda product, *tensors: product(*tensors))
    with torch.autocast(training, enabled=False):
        plain = gradients(training)  # what torch derives by itself
    assert all(torch.equal(plain[name], want[name]) for name in want)
    torch.backends.cuda.matmul.allow_tf32 = True  # as the fixture left it
    with Tf32(), Spy(MODULES) as spy, torch.autocast(training, enabled=False):
        lost = gradients(training)
    assert not spy.seen[None, 0]  # the products of the gradient itself
    assert not any(torch.equal(lost[name], want[name]) for name in want)


def test_a_second_derivative_goes_through():
    a, b = torch.rand(4, 3, dtype=torch.float64, requires_grad=True), torch.rand(3, 3).double()
    f = lambda x: exact_gradient.exactly(lambda v: (v @ b).square(), x)  # noqa: E731
    assert torch.autograd.gradcheck(f, a) and torch.autograd.gradgradcheck(f, a)


@pytest.mark.parametrize("device", DEVICES)
def test_what_tf32_would_do_to_positions(device, monkeypatch):
    """On 300 voxels per axis the positions of a guarded product are right, those of an unguarded one off
    by a good part of a voxel."""
    at = grid((300, 300, 300), (0.7, 0.7, 0.7))
    some = torch.randint(0, 300, (100_000, 3), generator=torch.Generator().manual_seed(1)).to(
        device
    )
    exact = torch.tensor(at.matrix, device=device)
    points = (some.double() @ exact[:3, :3].T + exact[:3, 3]).float()
    turned = np.linalg.inv(at.matrix) @ MOVE @ at.matrix
    want = some.double() @ torch.as_tensor(turned[:3, :3].T, device=device)
    want = want + torch.as_tensor(turned[:3, 3], device=device)
    flags = torch.backends.cuda.matmul
    before, flags.allow_tf32 = flags.allow_tf32, True

    def off():
        with Tf32():
            return float(
                (sampling.to_index(points, at, MOVE, np.zeros(3)) - want).norm(dim=1).max()
            )

    try:
        assert off() < 1e-3
        monkeypatch.setattr(exact_gradient, "exact_products", lambda t: contextlib.nullcontext())
        lost = off()
        assert flags.allow_tf32
    finally:
        flags.allow_tf32 = before
    print("largest error of a position, voxels:", lost)
    assert 0.05 < lost < 0.5
