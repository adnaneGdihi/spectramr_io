"""Complex noise adds as torch adds complex tensors (``a + alpha b``), checked live against the owners.

An infinite noise term turns the other part of the sum NaN in torch; native's ``add_scaled`` does
the same (``elementwise::add_alpha``). Inputs are finite: the infinite term comes from the scale.
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _degrade_owner import core_axis, registry_axis

SEED = 7


def x():
    g = torch.Generator().manual_seed(3)
    return torch.complex(torch.randn(2, 2, 6, 5, generator=g), torch.randn(2, 2, 6, 5, generator=g))


def same_nonfinite(got, want):
    a, b = got.view(np.float32), want.view(np.float32)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[np.isinf(b)], b[np.isinf(b)])


def test_complex_gaussian_with_an_infinite_sigma_is_nan_as_the_owner():
    opts = {"snr_min_db": -1000.0}
    want = registry_axis("complex_gaussian", x(), 1.0, SEED, **opts).numpy()
    xs = x().numpy()
    got = np.empty_like(xs)
    native.degrade_into("physics_registry", "complex_gaussian", xs, got, 1.0, SEED, options=opts)
    assert np.isnan(want.view(np.float32)).all()
    same_nonfinite(got, want)


@pytest.mark.parametrize("axis", ["gaussian_noise", "rician_noise"])
def test_core_noise_overflowing_its_scale_matches_the_owner(axis, monkeypatch):
    log: list = []
    xt, randn = x(), torch.randn  # built before the recorder: the log holds only the noise draws
    monkeypatch.setattr(torch, "randn", lambda *a, **k: log.append(randn(*a, **k)) or log[-1])
    with torch.no_grad():
        want = core_axis(axis, xt, 1e39, SEED)
    monkeypatch.undo()
    assert len(log) == 2
    draws = {"re": log[0].reshape(-1).numpy(), "im": log[1].reshape(-1).numpy()}
    xs = x().numpy()
    got = np.empty_like(xs)
    native.degrade_into("core_library", axis, xs, got, 1e39, SEED, draws=draws, pool="call")
    want = want.numpy()
    assert not np.isfinite(want.view(np.float32)).all()
    same_nonfinite(got, want)
