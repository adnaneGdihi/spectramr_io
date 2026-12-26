"""The 3-D non-uniform Fourier sum against the sum written out in float64."""

import math

import pytest
import torch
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
