"""Small eigen-decompositions in batches: the split changes no value, and no fit sends one large batch to the solver."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import diffusion as fits
from spectramr_io.diffusion import table

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))]  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [3, 6])
@pytest.mark.parametrize("count", [0, 5, 1000])
def test_a_split_batch_has_the_values_of_the_whole(monkeypatch, device, size, count):
    g = torch.Generator().manual_seed(size)
    a = torch.randn(count, size, size, generator=g, dtype=torch.float64, device="cpu").to(device)
    a = a + a.mT
    want = torch.linalg.eigh(a)
    monkeypatch.setattr(table, "EIGEN", 64)
    values, vectors = table.eigen(a)
    assert values.shape == (count, size) and vectors.shape == (count, size, size)
    torch.testing.assert_close(values, want.eigenvalues, rtol=1e-12, atol=1e-12)
    # A vector has no sign of its own.
    same = (vectors * want.eigenvectors).sum(1).abs()
    torch.testing.assert_close(same, torch.ones_like(same), rtol=0, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_no_fit_gives_the_solver_more_than_one_part(monkeypatch, device):
    seen, solver = [], torch.linalg.eigh

    def spy(x, *args, **kwargs):
        seen.append(len(x))
        return solver(x, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", spy)
    monkeypatch.setattr(table, "EIGEN", 50)
    g = torch.nn.functional.normalize(
        torch.randn(60, 3, generator=torch.Generator().manual_seed(1)), dim=1
    )
    b = torch.tensor([0.0] * 4 + [1000.0] * 28 + [2000.0] * 28)
    signal = torch.exp(-b * 1e-3 * (0.3 + g[:, 0] ** 2))[:, None].repeat(1, 130).to(device)
    given = {"bvals": b, "bvecs": g}
    fits.noddi(signal, **given)
    fits.kurtosis(signal, **given)
    one = b < 1500
    fits.fibre_response(signal[one], bvals=b[one], bvecs=g[one], lmax=4, voxel_count=20)
    assert len(seen) == 9 and max(seen) == 50
