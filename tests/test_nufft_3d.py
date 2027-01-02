"""The 3-D non-uniform Fourier sum against the sum written out in float64."""

import math

import pytest
import torch
from spectramr_io import nufft3d_adjoint, nufft3d_forward
from spectramr_io.nufft_3d import Lattice3d, Points3d, points_of

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cells", [(8, 32, 48), (1, 20, 16), (5, 9, 8)])
def test_any_points_take_the_dense_sum(device, cells):
    g = torch.Generator().manual_seed(0)
    # Beyond half a cycle per cell too: the sum is what it is there.
    k = (torch.rand(3, 300, dtype=torch.float64, generator=g) - 0.5) * 1.3
    x = torch.randn(2, *cells, dtype=torch.complex64, generator=g)
    origin = (cells[0] / 2 - 0.3, cells[1] / 2 + 0.5, cells[2] / 2)
    axes = [torch.arange(n, dtype=torch.float64) - c for n, c in zip(cells, origin, strict=True)]
    at = torch.stack([v.flatten() for v in torch.meshgrid(*axes, indexing="ij")])
    want = x.flatten(1).to(torch.complex128) @ torch.exp(-2j * math.pi * (k.T @ at)).T
    got = Points3d(k.to(device), cells, origin).forward(x.to(device)).cpu()
    assert got.dtype == torch.complex64
    assert float((got - want).norm() / want.norm()) < 3e-5


def test_what_it_does_not_take_is_refused():
    k = torch.zeros(3, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="float64"):
        Points3d(k.float(), (4, 4, 4), (0, 0, 0))
    with pytest.raises(ValueError, match="cycles per cell"):
        Points3d(k + float("nan"), (4, 4, 4), (0, 0, 0))
    with pytest.raises(ValueError, match="complex64"):
        Points3d(k, (4, 4, 4), (0, 0, 0)).forward(torch.zeros(1, 4, 4, 5, dtype=torch.complex64))


@pytest.mark.parametrize("device", DEVICES)
def test_lines_of_a_lattice_are_summed_axis_by_axis(device):
    g = torch.Generator().manual_seed(0)
    cells, origin = (4, 10, 12), (1.5, 5.5, 6.5)
    line = torch.stack([(torch.arange(24) // 6 - 2) / 4, (torch.arange(24) % 6 - 3) / 10]).double()
    along = (torch.arange(6, dtype=torch.float64) - 3) / 12
    k = torch.stack([*line[:, :, None].expand(2, 24, 6), along.expand(24, 6)]).to(device)
    x = torch.randn(3, *cells, dtype=torch.complex64, generator=g).to(device)
    exact = points_of(k, cells, origin)
    assert isinstance(exact, Lattice3d)
    want = Points3d(k.flatten(1), cells, origin).forward(x)
    assert float((exact.forward(x) - want).norm() / want.norm()) < 3e-5
    k[2, 3] += 1e-3  # one line shifted along x
    assert isinstance(points_of(k, cells, origin), Points3d)


def _case(size, m=400, coils=2):
    g = torch.Generator().manual_seed(1)
    traj = (torch.rand(3, m, generator=g) * 2 - 1) * math.pi
    traj[:, 0], traj[:, 1] = math.pi, -math.pi  # the edges, where the taps wrap
    x = torch.randn(coils, *size, dtype=torch.complex64, generator=g)
    y = torch.randn(coils, m, dtype=torch.complex64, generator=g)
    return traj, x, y, torch.rand(m, generator=g)


def _dft(traj, size):
    axes = [torch.arange(n, dtype=torch.float64) - n // 2 for n in size]
    at = torch.stack([v.flatten() for v in torch.meshgrid(*axes, indexing="ij")])
    return torch.exp(-1j * (traj.double().T @ at))  # (M, cells)


def _off(got, want):
    return float((got.cpu() - want).norm() / want.norm())


SIZES = [(8, 12, 16), (7, 9, 11), (6, 15, 10), (1, 12, 9)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", SIZES)
def test_a_trajectory_takes_the_dense_sums(device, size):
    traj, x, y, w = _case(size)
    dft, c128 = _dft(traj, size), torch.complex128
    seen = {}
    got = nufft3d_forward(traj.to(device), x.to(device), provenance=seen)
    assert got.device.type == device and seen["backends"] == {"nufft:forward3d": device}
    assert _off(got, x.flatten(1).to(c128) @ dft.T) < 3e-5
    for weights in (None, w):
        on = None if weights is None else weights.to(device)
        got = nufft3d_adjoint(traj.to(device), y.to(device), size, on)
        assert got.dtype == torch.complex64 and got.device.type == device
        full = y.to(c128) * (1 if weights is None else weights)
        assert _off(got, (full @ dft.conj()).view(-1, *size)) < 3e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", SIZES)
def test_the_adjoint_is_the_adjoint(device, size):
    traj, x, y, _ = _case(size)
    ax = nufft3d_forward(traj.to(device), x.to(device)).cpu().to(torch.complex128)
    ahy = nufft3d_adjoint(traj.to(device), y.to(device), size).cpu().to(torch.complex128)
    left, right = (
        torch.vdot(y.flatten().to(ax.dtype), ax.flatten()),
        torch.vdot(ahy.flatten(), x.flatten().to(ax.dtype)),
    )
    assert abs(left - right) < 1e-6 * float(ax.norm() * y.norm())


@pytest.mark.parametrize("device", DEVICES)
def test_points_off_the_grid_and_a_narrow_band_have_an_adjoint(device):
    # Beyond a cycle per cell on the first axis, so its band holds some grid cells twice.
    g = torch.Generator().manual_seed(2)
    cells, origin = (5, 12, 16), (1.5, 6.5, 8.0)
    k = (torch.rand(3, 300, dtype=torch.float64, generator=g) - 0.5) * torch.tensor(
        [[3.0], [1.3], [0.2]]
    )
    x = torch.randn(2, *cells, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(2, 300, dtype=torch.complex64, generator=g).to(device)
    points = Points3d(k.to(device), cells, origin)
    ax = points.forward(x)
    gap = torch.vdot(y.flatten(), ax.flatten()) - torch.vdot(
        points.adjoint(y).flatten(), x.flatten()
    )
    assert float(gap.abs()) < 1e-6 * float(ax.norm() * y.norm())
    some = torch.tensor([2, 0], device=device)
    points.per_line = 100
    few = points.lines(some)
    zero = torch.zeros_like(y).unflatten(1, (3, 100))
    zero[:, some] = y.unflatten(1, (3, 100))[:, some]
    got = few.adjoint(y.unflatten(1, (3, 100))[:, some].flatten(1))
    assert _off(got, points.adjoint(zero.flatten(1)).cpu()) < 1e-6


def test_one_slice_is_the_2d_kernel():
    from spectramr_io import _native

    traj, x, y, w = _case((1, 24, 21))
    traj[0] = 0
    k2 = traj[1:].contiguous().numpy()
    want = torch.empty(2, 400, dtype=torch.complex64)
    _native.nufft2d_forward_into(k2, x[:, 0].contiguous().numpy(), want.numpy())
    assert _off(nufft3d_forward(traj, x), want) < 3e-5
    want = torch.empty(2, 24, 21, dtype=torch.complex64)
    _native.nufft2d_adjoint_into(k2, y.numpy(), want.numpy(), weights=w.numpy())
    assert _off(nufft3d_adjoint(traj, y, (1, 24, 21), w)[:, 0], want) < 3e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("size", [(32, 40, 48), (31, 45, 27)])
def test_cuda_agrees_with_the_cpu(size):
    traj, x, y, w = _case(size, m=50_000, coils=4)
    assert _off(nufft3d_forward(traj.cuda(), x.cuda()), nufft3d_forward(traj, x)) < 2e-6
    got = nufft3d_adjoint(traj.cuda(), y.cuda(), size, w.cuda())
    assert _off(got, nufft3d_adjoint(traj, y, size, w)) < 2e-6


def test_leading_axes_and_lazy_conjugates():
    traj, x, y, _ = _case((4, 6, 5), coils=6)
    many = nufft3d_forward(traj, x.view(2, 3, 4, 6, 5))
    assert many.shape == (2, 3, 400) and _off(many.flatten(0, 1), nufft3d_forward(traj, x)) < 1e-6
    assert nufft3d_adjoint(traj, y.view(2, 3, -1), (4, 6, 5)).shape == (2, 3, 4, 6, 5)
    assert nufft3d_forward(traj, x[0]).shape == (400,)
    assert torch.equal(nufft3d_adjoint(traj, y.conj(), (4, 6, 5)),
                       nufft3d_adjoint(traj, y.conj().resolve_conj(), (4, 6, 5)))  # fmt: skip


def test_a_trajectory_it_does_not_take_is_refused():
    traj, x, y, w = _case((4, 6, 5))
    size = (4, 6, 5)
    with pytest.raises(ValueError, match=r"float32 \(3, M\)"):
        nufft3d_forward(traj.double(), x)
    with pytest.raises(ValueError, match=r"float32 \(3, M\)"):
        nufft3d_forward(traj[:2], x)
    for bad in (float("nan"), float("inf"), 3.15):
        off = traj.clone()
        off[1, 7] = bad
        with pytest.raises(ValueError, match="radians per voxel"):
            nufft3d_adjoint(off, y, size)
    with pytest.raises(ValueError, match="three positive sides"):
        nufft3d_adjoint(traj, y, (4, 6))
    with pytest.raises(ValueError, match="samples must be"):
        nufft3d_adjoint(traj, y[:, :-1], size)
    with pytest.raises(ValueError, match="weights must be float32"):
        nufft3d_adjoint(traj, y, size, w.double())
    with pytest.raises(ValueError, match="requires grad"):
        nufft3d_forward(traj, x.clone().requires_grad_())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lead", [(0,), (2, 0), (0, 3)])
def test_an_empty_batch_gives_an_empty_result(device, lead):
    size, traj = (4, 6, 5), _case((4, 6, 5))[0].to(device)
    images = torch.zeros(*lead, *size, dtype=torch.complex64, device=device)
    got = nufft3d_forward(traj, images)
    assert got.shape == (*lead, 400) and got.dtype == torch.complex64 and got.device == traj.device
    got = nufft3d_adjoint(traj, got, size, torch.ones(400, device=device))
    assert got.shape == images.shape and got.dtype == torch.complex64


def test_a_refused_dtype_is_named():
    traj, x, y, _ = _case((4, 6, 5))
    with pytest.raises(ValueError, match="got torch.complex128"):
        nufft3d_forward(traj, x.to(torch.complex128))
    with pytest.raises(ValueError, match="got torch.complex128"):
        nufft3d_adjoint(traj, y.to(torch.complex128), (4, 6, 5))


def test_the_largest_angle_is_the_2d_kernels():
    from spectramr_io import _native

    def takes(call):
        try:
            call()
        except ValueError:
            return False
        return True

    def both(k):
        flat = torch.tensor([[k], [0.0]]).numpy()
        image, out = torch.zeros(8, 8, dtype=torch.complex64), torch.zeros(1, dtype=torch.complex64)
        return (
            takes(lambda: _native.nufft2d_forward_into(flat, image.numpy(), out.numpy())),
            takes(lambda: nufft3d_forward(torch.tensor([[k], [0.0], [0.0]]), image[None])),
        )

    k, seen = torch.tensor(math.pi), []
    for _ in range(24):  # one float32 step at a time, past the bound
        seen.append(both(float(k)))
        k = torch.nextafter(k, torch.tensor(4.0))
    assert all(a == b for a, b in seen) and seen[0] == (True, True) and seen[-1] == (False, False)
