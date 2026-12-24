"""Where ``quest`` and ``spectrum_basis_fit`` have no answer, or are asked outside their defaults: what
is returned must be right or marked, with the reason."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy.optimize")
from _spectro_problems import DT, F0, SPINS, metabolites, mixture, noise
from spectramr_io import solvers
from test_solvers_fit_lm import DEVICES, solve  # noqa: F401  (the fixture)

N, AMOUNTS = 1024, np.array([10.0, 8.0, 2.0, 9.0, 6.0, 2.0])
PRIORS = {"shift_sd": 0.5, "broadening_sd": 1.0}
METHODS = {"quest": PRIORS, "spectrum_basis_fit": {"f0_mhz": F0}}
#: The metabolites with an amount that noise does not hide.
MAIN = [0, 1, 3, 4]


@pytest.fixture(scope="module")
def basis():
    return metabolites(list(SPINS), N)


def spectra(basis, shift, width, sigma, seed):
    """Voxels with the common frequency ``shift (V,)`` Hz; the data and the amounts."""
    rng, k, v = np.random.default_rng(seed), len(basis), len(shift)
    a = AMOUNTS[:, None] * rng.uniform(0.5, 1.5, (k, v))
    s = shift + rng.normal(0, 0.3, (k, v))
    y = mixture(basis, a, s, np.broadcast_to(width, (k, v)), rng.uniform(-3, 3, v))
    return y + noise(y.shape, sigma, seed + 1), a


def fit(solve, name, y, basis, **kw):  # noqa: F811
    arrays = {"basis": np.asarray(basis, np.complex64)}
    kw = {"dt": DT, **METHODS[name], **kw}
    return solve(name, np.asarray(y, np.complex64)[:, None], arrays, **kw)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("beyond", [13.0, 30.0])
def test_a_frequency_beyond_shift_max_is_not_valid(solve, basis, name, beyond):  # noqa: F811
    """Just beyond, the fit ends on the bound; far beyond, on lines of other metabolites."""
    y, _ = spectra(basis, np.where(np.arange(100) % 2, beyond, -beyond), 4.0, 1.0, 3)
    r = fit(solve, name, y, basis)
    assert not r["valid"].any()
    assert set(np.unique(r["reason"])) <= {2, 3, 5}
    assert np.isnan(r["amplitudes"]).all()


@pytest.mark.parametrize("name", METHODS)
def test_a_wide_search_finds_narrow_lines(solve, basis, name):  # noqa: F811
    """The starts stay 2.5 Hz apart however far shift_max reaches."""
    shift = np.random.default_rng(4).uniform(-190, 190, 150)
    y, a = spectra(basis, shift, 1.0, 1.0, 5)
    r = fit(solve, name, y, basis, shift_max=200.0)
    assert (r["valid"] == 1).all()
    off, sd = np.abs(r["amplitudes"][:, 0] - a)[MAIN], r["crlb"][:, 0, 0][MAIN]
    assert (off < 8 * sd).all()
    # A line that the shift takes out of the ppm window has a deviation as large as its amount.
    seen = np.broadcast_to((name == "quest") | (np.abs(shift) < 60), off.shape)
    assert (off < 0.3 * a[MAIN])[seen].all()


def test_the_spectrum_fit_ends_on_noisy_voxels(solve, basis):  # noqa: F811
    rng = np.random.default_rng(6)
    y, a = spectra(basis, rng.uniform(-9, 9, 200), rng.uniform(2, 10, 200), 5.0, 7)
    r = fit(solve, "spectrum_basis_fit", y, basis)
    assert not (r["reason"] == 5).any()
    ok = r["valid"][0] == 1
    assert ok.mean() > 0.95
    off = (r["amplitudes"][:, 0] - a) / r["crlb"][:, 0, 0]
    assert (np.abs(off[MAIN][:, ok]) < 8).all()


@pytest.mark.parametrize("device", DEVICES)
def test_a_first_pass_that_fails_gives_its_own_reason(basis, device):
    y, _ = spectra(basis, np.array([1.0, 13.0, 2.0]), 4.0, 1.0, 8)
    y[:, 2] = 0
    y = torch.as_tensor(y.astype(np.complex64)[:, None]).to(device)
    arrays = {"basis": torch.as_tensor(basis.astype(np.complex64)).to(device)}
    kw: dict[str, Any] = {"dt": DT, "n_truncate": 20, "subtract_background": True, **PRIORS}
    full = solvers.solve("quest", y, arrays=arrays, **kw)
    assert full.outputs["reason"].cpu().ravel().tolist() == [0, 2, 1]
    assert full.outputs["valid"].cpu().ravel().tolist() == [1, 0, 0]
    short = solvers.solve("quest", y, arrays=arrays, max_iter=2, **kw)
    assert short.outputs["reason"].cpu().ravel().tolist() == [5, 5, 1]
    # 0: some voxel ran out of steps.
    assert float(short.info["status"]) == 0


@pytest.mark.parametrize("name", METHODS)
def test_an_odd_length_and_the_order_of_the_voxels(basis, name):
    n, plane = 701, (2, 3)
    y, a = spectra(basis[:, :n], np.arange(6.0) - 2, 4.0, 0.0, 9)
    kw: dict[str, Any] = {"dt": DT, **METHODS[name]}
    arrays = {"basis": torch.as_tensor(basis[:, :n].astype(np.complex64))}
    items = np.stack([y, y[:, ::-1]]).astype(np.complex64).reshape(2, n, *plane)
    r = solvers.solve(name, torch.as_tensor(items), arrays=arrays, **kw).outputs
    got = r["amplitudes"].numpy().reshape(2, -1, 6)
    np.testing.assert_allclose(got[0], a, rtol=1e-2)
    np.testing.assert_allclose(got[1], got[0][:, ::-1], rtol=1e-6)


def test_more_voxels_than_one_launch_holds(solve):  # noqa: F811
    n, voxels = 40, 65536 + 9
    t = 1e-3 * np.arange(n)
    line = np.exp((2j * np.pi * 60 - 10) * t)
    broad = 0.5 * np.exp((-2j * np.pi * 90 - 200) * t)
    scale = 1 + np.arange(voxels) % 7
    kw: dict[str, Any] = {"n_truncate": 12, "subtract_background": True, "dt": 1e-3}
    kw.update(background_points=16, background_rank=1)
    r = fit(solve, "quest", (line + broad)[:, None] * scale, line[None], **kw)
    assert (r["valid"] == 1).all()
    np.testing.assert_allclose(r["amplitudes"][0, 0], scale, rtol=0.05)
    np.testing.assert_allclose(r["amplitudes"][0, 0] / scale, r["amplitudes"][0, 0, 0], rtol=1e-3)


def test_a_knot_spacing_of_nothing_is_refused(solve, basis):  # noqa: F811
    y, _ = spectra(basis, np.zeros(1), 4.0, 1.0, 10)
    with pytest.raises(ValueError, match="baseline splines"):
        fit(solve, "spectrum_basis_fit", y, basis, knot_spacing=1e-300)
