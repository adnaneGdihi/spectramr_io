"""D59 ``offres_blur_noncartesian`` against its owner (``degrade_catalogue_offres_golden.npz``).

The owner's field draws are injected; the change ``out - x`` agrees within ``OFFRES_RTOL`` of the
owner's change, bitwise at θ = 0 (the owner returns ``x``). The bound is set against the exact
time-segmented operator (every NUFFT an exact non-uniform DFT): the owner's own change is within
``OWNER_EXACT`` of it (torchkbnufft's table interpolation), the native one within 3.5e-5.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_native")
sources = pytest.importorskip("spectramr.data.transforms.sim2rank_sources")
geometry = pytest.importorskip("spectramr.infrastructure.physics.degradations.geometry")

AXIS = "offres_blur_noncartesian"
Z = np.load(Path(__file__).parent / "goldens" / "degrade_catalogue_offres_golden.npz")
#: The owner's worst change against the exact operator (24 cases up to 32 x 32).
OWNER_EXACT = 7.3e-4
#: Of the owner's change's peak; native against the owner measured at most 7.2e-4.
OFFRES_RTOL = 2e-3
MASTER = 20261207
RNG = np.random.default_rng(59)
X = (RNG.standard_normal((2, 2, 14, 11)) + 1j * RNG.standard_normal((2, 2, 14, 11))).astype(
    np.complex64
)


def cases():
    for key in Z.files:
        if key.startswith("out__"):
            _, _, _, variant, kind, theta = key.split("__")
            yield variant, kind, float(theta)


def degrade(x, theta, threads=None, **kw):
    out = np.empty_like(x)
    native.degrade_into("physics_registry", AXIS, x, out, theta, MASTER, threads=threads, **kw)
    return out


@pytest.mark.parametrize("variant, kind, theta", sorted(cases()))
def test_parity_given_the_owner_draws(variant, kind, theta):
    case = f"physics_registry__{AXIS}__{variant}__{kind}__{theta}"
    draws = {k.rsplit("__", 1)[1]: Z[k] for k in Z.files if k.startswith(f"draw__{case}__")}
    opts = json.loads(str(Z[f"opts__{AXIS}__{variant}"]))
    x, want = Z[f"x__{kind}"], Z[f"out__{case}"]
    out = np.empty_like(x)
    native.degrade_into(
        "physics_registry", AXIS, x, out, theta, int(Z["meta__master"]), options=opts or None,
        draws=draws,
    )  # fmt: skip
    assert out.dtype == want.dtype and out.shape == want.shape
    if theta == 0:
        assert np.array_equal(out.view(np.uint8), want.view(np.uint8))
        return
    change = np.abs(want - x).max()
    assert change > 0
    assert np.abs(out - want).max() <= OFFRES_RTOL * change


def test_native_draws_are_the_stream_at_the_documented_layout():
    u = np.empty(16 * X.shape[0], np.float32)
    native.stream_fill_uniform(MASTER, "degradation_axis", [AXIS], u, 0)
    assert np.array_equal(degrade(X, 0.6), degrade(X, 0.6, draws={"rand": u}))


def test_the_native_realisation_does_not_depend_on_the_thread_count():
    assert np.array_equal(degrade(X, 0.6, threads=1), degrade(X, 0.6, threads=4))


def owner(x, theta, opts):
    bound = sources.SOURCES["physics_registry"].bind(AXIS, dict(opts), {})
    geom = geometry.AcquisitionGeometry(mode=geometry.AcquisitionMode.SLICE_2D, voxel_mm=None)
    return bound.run(torch.from_numpy(x), theta, MASTER, geometry=geom, inputs={})


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"t_ro_ms": 0.0}, "t_ro_ms must be positive, got 0.0"),
        ({"t_ro_ms": -2}, "t_ro_ms must be positive, got -2"),
        ({"n_spokes": 0}, "n_spokes >= 1 and samples_per_spoke >= 2 required, got 0, 14"),
        ({"samples_per_spoke": 1}, "n_spokes >= 1 and samples_per_spoke >= 2 required, got 22, 1"),
    ],
)
def test_option_errors_are_the_owners(opts, match):
    with pytest.raises(ValueError, match=match):
        owner(X, 0.5, opts)
    with pytest.raises(ValueError, match=match):
        degrade(X, 0.5, options=opts)


@pytest.mark.parametrize("name", ["b0_map_hz", "trajectory", "readout_times_s"])
def test_tensor_options_are_refused_by_name(name):
    with pytest.raises(ValueError, match=f"{name} is not served natively"):
        degrade(X, 0.5, options={name: 1.0})
    assert np.array_equal(degrade(X, 0.5, options={name: None}), degrade(X, 0.5))
