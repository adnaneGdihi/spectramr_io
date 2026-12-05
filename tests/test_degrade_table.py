"""The degradation entry point against the live owners: names, refusals, seeds, θ, options.

The Rust table must hold exactly the 92 names the loader's sources offer, refuse exactly the
pairs the binder refuses (with the owner's reason), and seed every call as
``derive_axis_seed(master, scope)`` does.
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
sources = pytest.importorskip("spectramr.data.transforms.sim2rank_sources")
from spectramr.infrastructure.physics.degradations.geometry import AcquisitionMode  # noqa: E402
from spectramr.infrastructure.physics.degradations.registry import (  # noqa: E402
    DEGRADATION_REGISTRY,
    derive_axis_seed,
)

TABLE = native.degrade_table()
SCOPE = {
    "physics_registry": "{}",
    "core_library": "core_library/{}",
    "twin_native": "twin_native/{}",
}


def names(source):
    return [n for s, n, _ in TABLE if s == source]


def test_the_table_holds_the_owners_names_in_order():
    for source in SCOPE:
        assert names(source) == list(sources.SOURCES[source].axes()), source
    assert names("physics_registry") == list(DEGRADATION_REGISTRY)
    assert len(TABLE) == 92


def test_refused_pairs_are_the_binders_refusals():
    no_2d = {
        n
        for n, spec in DEGRADATION_REGISTRY.items()
        if AcquisitionMode.SLICE_2D not in spec.implementations
    }
    refused = {n for s, n, st in TABLE if st == "refused"}
    assert refused == no_2d and len(refused) == 5
    x = np.zeros((1, 1, 4, 4), np.float32)
    for name in sorted(refused):
        with pytest.raises(ValueError) as native_err:
            native.degrade_into("physics_registry", name, x, np.empty_like(x), 0.5, 1)
        with pytest.raises(ValueError) as owner_err:
            sources.SOURCES["physics_registry"].bind(name, {}, {})
        assert str(owner_err.value) in str(native_err.value).replace('"', "'"), name


def test_seeds_are_the_owners_for_every_name():
    for source, name, _ in TABLE:
        scope = SCOPE[source].format(name)
        for master in (0, 1, 2**31 - 2, 20261205):
            assert native.degrade_seed(source, name, master) == derive_axis_seed(master, scope)


def test_unknown_planned_and_bad_calls_raise():
    x = np.zeros((1, 1, 4, 4), np.float32)
    out = np.empty_like(x)
    with pytest.raises(KeyError, match="Unknown degradation"):
        native.degrade_into("physics_registry", "nope", x, out, 0.5, 1)
    with pytest.raises(ValueError, match="has no operation"):
        native.degrade_into("core_library", "nope", x, out, 0.5, 1)
    with pytest.raises(ValueError, match="unknown source"):
        native.degrade_into("elsewhere", "rician", x, out, 0.5, 1)
    with pytest.raises(NotImplementedError, match="planned"):
        native.degrade_into("physics_registry", "metal_artifact", x, out, 0.5, 1)
    with pytest.raises(NotImplementedError, match="planned"):
        native.degrade_into("twin_native", "noise", x, out, 0.5, 1)
    with pytest.raises(TypeError, match="unexpected keyword"):
        native.degrade_into("physics_registry", "rician", x, out, 0.5, 1, options={"sigma": 1.0})
    with pytest.raises(ValueError, match="takes no axis_kwargs"):
        native.degrade_into("core_library", "gamma", x, out, 0.5, 1, options={"g": 1.0})
    with pytest.raises(ValueError, match="4-D"):
        native.degrade_into("physics_registry", "rician", x[0], out[0], 0.5, 1)
    with pytest.raises(TypeError):
        native.degrade_into(
            "physics_registry", "rician", x.astype(np.float64), out.astype(np.float64), 0.5, 1
        )
    with pytest.raises(ValueError, match="overlap"):
        native.degrade_into("physics_registry", "rician", x, x, 0.5, 1)


def test_the_binder_rejects_the_same_options():
    with pytest.raises(TypeError):
        sources.SOURCES["physics_registry"].bind("rician", {"sigma": 1.0}, {})
    with pytest.raises(ValueError):
        sources.SOURCES["core_library"].bind("gamma", {"g": 1.0}, {})


def test_theta_is_clamped_as_the_owner_clamps_it():
    # registry.apply_degradation: max(0.0, min(1.0, theta)), so NaN is 1.0 in Python.
    assert max(0.0, min(1.0, float("nan"))) == 1.0
    rng = np.random.default_rng(0)
    x = np.abs(rng.standard_normal((2, 2, 6, 5))).astype(np.float32)

    def run(theta, source="physics_registry", axis="rician"):
        out = np.empty_like(x)
        pool = "call" if axis == "contrast" else None
        native.degrade_into(source, axis, x, out, theta, 7, pool=pool)
        return out

    np.testing.assert_array_equal(run(float("nan")), run(1.0))
    np.testing.assert_array_equal(run(1.5), run(1.0))
    np.testing.assert_array_equal(run(-0.5), x)
    # Core ops take theta as given, as the core binder passes it.
    assert not np.array_equal(
        run(1.5, "core_library", "contrast"), run(1.0, "core_library", "contrast")
    )
