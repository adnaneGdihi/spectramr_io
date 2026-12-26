"""Kurtosis recovery on signals of the model itself and against the analytic kurtosis of a
mixture of Gaussian compartments (Jensen et al. 2005: ``K = 3 var(D) / mean(D)^2``)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _diffusion import DEVICES, compartments, device, rotation, table
from spectramr_io import diffusion
from spectramr_io.diffusion.kurtosis import QUARTIC
from spectramr_io.diffusion.sphere import hemisphere


def model_signal(b, g, tensor, excess, s0=900.0):
    """``ln S = ln S0 - b D(n) + b^2/6 MD^2 W(n)`` with ``W`` of an isotropic kurtosis."""
    md = np.trace(tensor) / 3
    d = np.einsum("ei,ij,ej->e", g, tensor, g)
    w = excess * (g**2).sum(1) ** 2  # isotropic: W(n) = K |n|^4
    return s0 * np.exp(-b * d + (b * md) ** 2 / 6 * w)


@pytest.mark.parametrize("dev", DEVICES)
def test_recovers_the_model(dev):
    b, g = table()
    r = rotation(1)
    tensor = r @ np.diag([1.7e-3, 0.5e-3, 0.3e-3]) @ r.T
    y = np.stack([model_signal(b, g, tensor, k) for k in (0.4, 0.8, 1.2)], 1)
    out = diffusion.kurtosis(torch.tensor(y, device=device(dev)), b, g)
    assert out["valid"].all()
    md = np.trace(tensor) / 3
    np.testing.assert_allclose(out["md"].cpu(), md, rtol=1e-6)
    values = np.array([1.7, 0.5, 0.3])
    fa = np.sqrt(1.5 * ((values - values.mean()) ** 2).sum() / (values**2).sum())
    np.testing.assert_allclose(out["fa"].cpu(), fa, rtol=1e-6)
    np.testing.assert_allclose(out["ad"].cpu(), 1.7e-3, rtol=1e-6)
    np.testing.assert_allclose(out["rd"].cpu(), 0.4e-3, rtol=1e-6)
    assert abs(np.abs(out["direction"].cpu().numpy()[:, 0] @ r[:, 0]) - 1) < 1e-6
    dirs = hemisphere(4000)
    d = np.einsum("ei,ij,ej->e", dirs, tensor, dirs)
    for i, k in enumerate((0.4, 0.8, 1.2)):
        want = k * md**2 / d**2  # K(n) = MD^2 W / D(n)^2
        assert abs(float(out["mk"][i]) / want.mean() - 1) < 2e-3
        assert abs(float(out["ak"][i]) - k * md**2 / 1.7e-3**2) < 1e-6
        perp = [
            r[:, 1] * np.cos(t) + r[:, 2] * np.sin(t) for t in np.linspace(0, np.pi, 400, False)
        ]
        ring = k * md**2 / np.array([p @ tensor @ p for p in perp]) ** 2
        assert abs(float(out["rk"][i]) / ring.mean() - 1) < 1e-5


@pytest.mark.parametrize("dev", DEVICES)
def test_two_pools_have_their_analytic_kurtosis(dev):
    """Equal pools of isotropic D1, D2 at low b: ``K = 3 f(1-f)(D1-D2)^2 / Dmean^2``."""
    b, g = table(shells=(300.0, 600.0))
    d1, d2, f = 1.2e-3, 0.6e-3, 0.5
    y = compartments(b, g, [f, 1 - f], [np.eye(3) * d1, np.eye(3) * d2])
    out = diffusion.kurtosis(torch.tensor(y[:, None], device=device(dev)), b, g)
    mean = f * d1 + (1 - f) * d2
    want = 3 * f * (1 - f) * (d1 - d2) ** 2 / mean**2
    assert abs(float(out["mk"][0]) / want - 1) < 0.05
    assert abs(float(out["md"][0]) / mean - 1) < 0.01


def test_noise_and_refusals():
    b, g = table()
    r = rotation(2)
    tensor = r @ np.diag([1.5e-3, 0.4e-3, 0.4e-3]) @ r.T
    clean = model_signal(b, g, tensor, 0.9)
    rng = np.random.default_rng(0)
    y = np.abs(clean[:, None] + rng.normal(0, 900 / 50, (len(b), 500)))
    out = diffusion.kurtosis(torch.tensor(y), b, g)
    assert out["valid"].float().mean() > 0.99
    assert abs(float(out["md"].median()) / (2.3e-3 / 3) - 1) < 0.03
    one = table(shells=(1000.0,))
    with pytest.raises(ValueError, match="two nonzero shells"):
        diffusion.kurtosis(torch.ones(len(one[0]), 2), *one)
    zero = diffusion.kurtosis(torch.zeros(len(b), 1), b, g)
    assert not zero["valid"].any() and zero["mk"].isnan().all()


def test_the_tensor_order_is_dti_wls_order():
    b, g = table()
    r = rotation(3)
    tensor = r @ np.diag([1.6e-3, 0.7e-3, 0.3e-3]) @ r.T
    out = diffusion.kurtosis(torch.tensor(model_signal(b, g, tensor, 0.0)[:, None]), b, g)
    want = [tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]
    np.testing.assert_allclose(out["tensor"][:, 0], want, atol=1e-10)
    assert len(QUARTIC) == 15 and out["kurtosis_tensor"].abs().max() < 1e-6
