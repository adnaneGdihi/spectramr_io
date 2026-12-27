"""NODDI recovery of signals integrated numerically over the sphere, not by the fit's series."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _diffusion import DEVICES, device, rotation, table
from spectramr_io import diffusion
from spectramr_io.diffusion.noddi import D_FREE, D_PARALLEL
from spectramr_io.diffusion.sphere import hemisphere

B, G = table(shells=(700.0, 2000.0), directions=45, b0=6)


def integrated(vic, odi, viso, mu, s0=1000.0):
    n = hemisphere(20000)
    w = np.exp(((n @ mu) ** 2 - 1) / np.tan(odi * np.pi / 2))
    w /= w.sum()
    stick = np.exp(-B[:, None] * D_PARALLEL * (G @ n.T) ** 2) @ w
    perp = D_PARALLEL * (1 - vic)
    hindered = perp * np.eye(3) + (D_PARALLEL - perp) * np.einsum("n,ni,nj->ij", w, n, n)
    outer = np.exp(-B * np.einsum("ei,ij,ej->e", G, hindered, G))
    return s0 * ((1 - viso) * (vic * stick + (1 - vic) * outer) + viso * np.exp(-B * D_FREE))


CASES = [(0.35, 0.08, 0.0), (0.6, 0.2, 0.1), (0.75, 0.45, 0.25), (0.5, 0.6, 0.05)]


@pytest.mark.parametrize("dev", DEVICES)
def test_recovers_integrated_signals(dev):
    y = np.stack([integrated(*c, rotation(k)[:, 0]) for k, c in enumerate(CASES)], 1)
    y = np.concatenate([y, np.zeros((len(B), 1))], 1)
    out = diffusion.noddi(torch.tensor(y, device=device(dev)), B, G)
    assert out["valid"].tolist() == [True] * 4 + [False]
    for i, name in enumerate(("vic", "odi", "viso")):
        got = out[name].cpu().numpy()
        np.testing.assert_allclose(got[:4], [c[i] for c in CASES], atol=0.005)
        assert np.isnan(got[4])
    assert float(out["residual"][:4].max()) < 1e-3


def test_needs_two_shells():
    one = table(shells=(1000.0,))
    with pytest.raises(ValueError, match="two shells"):
        diffusion.noddi(torch.ones(len(one[0]), 2), *one)
