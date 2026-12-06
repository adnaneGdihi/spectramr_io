"""Complex noise adds as torch adds complex tensors (``a + alpha b``), checked live against the owners.

An infinite noise term turns the other part of the sum NaN in torch; native's ``add_scaled`` does
the same (``elementwise::add_alpha``). Inputs are finite: the infinite term comes from the scale.
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
torch = pytest.importorskip("torch")
from goldens.gen_degrade_signal_golden import GEOM, recorded  # noqa: E402
from spectramr.data.transforms.sim2rank_sources import SOURCES  # noqa: E402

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
    want = SOURCES["physics_registry"].bind("complex_gaussian", dict(opts), {})
    want = want.run(x(), 1.0, SEED, geometry=GEOM, inputs={}).numpy()
    xs = x().numpy()
    got = np.empty_like(xs)
    native.degrade_into("physics_registry", "complex_gaussian", xs, got, 1.0, SEED, options=opts)
    assert np.isnan(want.view(np.float32)).all()
    same_nonfinite(got, want)


@pytest.mark.parametrize("axis", ["gaussian_noise", "rician_noise"])
def test_core_noise_overflowing_its_scale_matches_the_owner(axis):
    log: list = []
    xt = x()  # built outside the recorder, so the log holds only the owner's noise draws
    with recorded(torch, "randn", log), torch.no_grad():
        want = (
            SOURCES["core_library"].bind(axis, {}, {}).run(xt, 1e39, SEED, geometry=GEOM, inputs={})
        )
    assert len(log) == 2
    draws = {"re": log[0].reshape(-1).numpy(), "im": log[1].reshape(-1).numpy()}
    xs = x().numpy()
    got = np.empty_like(xs)
    native.degrade_into("core_library", axis, xs, got, 1e39, SEED, draws=draws, pool="call")
    want = want.numpy()
    assert not np.isfinite(want.view(np.float32)).all()
    same_nonfinite(got, want)
