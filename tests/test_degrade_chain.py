"""``DegradationChain`` against the owner's tests: construction refusals, ``with_thetas``, the
emitted twin block, and a compound that is bitwise the ``degrade_into`` calls of its links."""

from __future__ import annotations

import numpy as np
import pytest
from _degrade_inputs import with_voxel

nat = pytest.importorskip("spectramr_io")
from spectramr_io.degradation_chain import (
    ChainLink,
    DegradationChain,
    MissingInput,
    UnapplicableAxisError,
    UnreplayableAxisError,
)

REG, SEED = "physics_registry", 20261215
SPEC = (("complex_gaussian", 0.4), ("gradient_delay", 0.6), ("t2star_blur", 0.25))


def _chain(spec=SPEC[::2], requirements=()) -> DegradationChain:
    return DegradationChain([ChainLink(a, t) for a, t in spec], requirements)


def _x(c: int = 1) -> np.ndarray:
    rng = np.random.default_rng(5)
    shape = (1, c, 24, 20)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def test_rejects_unknown_axis() -> None:
    with pytest.raises(UnapplicableAxisError, match="not a known degradation"):
        _chain([("not_an_axis", 0.5)])


def test_rejects_native_only_axis_with_actionable_message() -> None:
    with pytest.raises(UnapplicableAxisError, match="native"):
        _chain([("motion", 0.5)])


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_rejects_theta_outside_unit_interval(bad) -> None:
    with pytest.raises(ValueError, match="theta"):
        _chain([("complex_gaussian", bad)])


def test_rejects_an_empty_chain() -> None:
    with pytest.raises(ValueError, match="at least one link"):
        DegradationChain([])


@pytest.mark.parametrize(
    "axis", ["b0", "chemical_shift", "gibbs", "gradient_nonlinearity", "magic_angle"]
)
def test_dual_bank_axis_is_refused_because_the_replay_would_drop_it(axis) -> None:
    with pytest.raises(UnreplayableAxisError, match="would not reproduce"):
        _chain([(axis, 0.5)])


def test_the_exceptions_are_value_errors() -> None:
    assert issubclass(UnapplicableAxisError, ValueError)
    assert issubclass(UnreplayableAxisError, ValueError)
    assert issubclass(MissingInput, ValueError)


def test_a_refused_registry_axis_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="no 2-D slice implementation"):
        _chain([("slice_crosstalk", 0.5)])


def test_a_requirement_is_checked_at_construction() -> None:
    with pytest.raises(MissingInput, match="requires input multicoil") as e:
        _chain([("coil_dropout", 0.5)])
    assert (e.value.name, e.value.requirement) == ("coil_dropout", "multicoil")
    assert _chain([("coil_dropout", 0.5)], ["multicoil"]).axes == ("coil_dropout",)
    with pytest.raises(MissingInput, match="qmaps"):
        _chain([("field_contrast", 0.5)])
    with pytest.raises(ValueError, match="unknown requirement"):
        _chain(requirements=["nope"])


def test_the_declared_requirements_are_the_live_registrys() -> None:
    reg = pytest.importorskip("spectramr.infrastructure.physics.degradations.registry")
    live = sorted((a, str(r)) for a, s in reg.DEGRADATION_REGISTRY.items() for r in s.requires)
    assert sorted(nat.degrade_chain_requirements()) == live


def test_with_thetas_rejects_a_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length"):
        _chain().with_thetas((0.1,))


def test_with_thetas_preserves_axes_and_order() -> None:
    updated = _chain().with_thetas((0.9, 0.1))
    assert updated.axes == ("complex_gaussian", "t2star_blur")
    assert updated.thetas == (0.9, 0.1)


def test_to_digital_twin_config_pins_native_stages_first_then_the_links() -> None:
    cfg = _chain().to_digital_twin_config()
    native = sorted(a for s, a, _ in nat.degrade_table() if s == "twin_native")
    assert cfg["enabled"] is True
    assert cfg["progressive_degradations"] == ["complex_gaussian", "t2star_blur"]
    assert cfg["degradation_ranges"] == {
        **dict.fromkeys(native, (0.0, 0.0)),
        "complex_gaussian": (0.4, 0.4),
        "t2star_blur": (0.25, 0.25),
    }
    assert list(cfg["degradation_ranges"])[: len(native)] == native
    assert "noise" not in cfg["progressive_degradations"]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_a_compound_is_bitwise_the_links_applied_one_at_a_time(k) -> None:
    torch = pytest.importorskip("torch")  # the magnitude is torch's complex abs, not numpy's
    x = _x()
    out = _chain(SPEC[:k]).apply(x, seed=SEED)
    cur = x
    for axis, theta in SPEC[:k]:
        nxt = np.empty_like(cur)
        nat.degrade_into(REG, axis, cur, nxt, theta, SEED, **with_voxel(axis, {}))
        cur = nxt
    assert out.dtype == np.float32
    assert np.array_equal(out.view(np.uint32), torch.from_numpy(cur).abs().numpy().view(np.uint32))


def test_apply_is_deterministic_for_a_fixed_seed_and_differs_across_seeds() -> None:
    x, c = _x(), _chain()
    assert np.array_equal(c.apply(x, seed=7), c.apply(x, seed=7))
    assert not np.array_equal(c.apply(x, seed=7), c.apply(x, seed=8))


def test_theta_zero_is_the_identity_for_the_axes_that_declare_it() -> None:
    x = np.random.default_rng(1).random((1, 1, 24, 20), dtype=np.float32)
    c = _chain([("t2star_blur", 0.0), ("resolution_snr", 0.0), ("cartesian_undersamp", 0.0)])
    assert np.allclose(c.apply(x, seed=3), np.abs(x), atol=1e-4)


def test_a_real_input_is_lifted_once_and_the_output_is_magnitude() -> None:
    x = np.random.default_rng(2).standard_normal((1, 1, 16, 16)).astype(np.float32)
    c = _chain()
    out = c.apply(x, seed=4)
    assert np.array_equal(out, c.apply(x.astype(np.complex64), seed=4))
    assert out.dtype == np.float32 and (out >= 0).all()


def test_a_multicoil_requirement_runs_once_declared() -> None:
    out = _chain([("coil_dropout", 0.5)], ["multicoil"]).apply(_x(4), seed=SEED)
    assert out.shape == (1, 4, 24, 20)


OPTS = {"snr_max_db": 20.0, "snr_min_db": 10.0}


def test_a_links_options_reach_its_kernel_and_equal_the_single_call_with_them() -> None:
    torch = pytest.importorskip("torch")
    x = _x()
    chain = DegradationChain(
        [ChainLink("complex_gaussian", 0.4, OPTS), ChainLink("t2star_blur", 0.25)]
    )
    mid = np.empty_like(x)
    nat.degrade_into(REG, "complex_gaussian", x, mid, 0.4, SEED, options=OPTS)
    end = np.empty_like(x)
    nat.degrade_into(REG, "t2star_blur", mid, end, 0.25, SEED)
    out = chain.apply(x, seed=SEED)
    assert np.array_equal(out.view(np.uint32), torch.from_numpy(end).abs().numpy().view(np.uint32))
    assert not np.array_equal(out, _chain(SPEC[::2]).apply(x, seed=SEED))


def test_options_survive_with_thetas_and_are_part_of_the_links_identity() -> None:
    c = DegradationChain([ChainLink("complex_gaussian", 0.4, OPTS)])
    d = c.with_thetas((0.9,))
    assert d.links[0].options == OPTS and d.thetas == (0.9,)
    assert ChainLink("complex_gaussian", 0.4, OPTS) != ChainLink("complex_gaussian", 0.4)


def test_an_option_the_axis_does_not_take_is_refused_at_construction() -> None:
    with pytest.raises(TypeError, match='unexpected keyword argument "nope"'):
        DegradationChain([ChainLink("complex_gaussian", 0.4, {"nope": 1.0})])


def test_an_option_of_the_wrong_type_is_refused_at_construction() -> None:
    with pytest.raises(TypeError, match="echo"):
        DegradationChain([ChainLink("t2star_blur", 0.4, {"echo": 5.0})])


def test_a_value_the_kernel_checks_at_run_is_refused_when_applied() -> None:
    chain = DegradationChain([ChainLink("t2star_blur", 0.4, {"echo": "not_an_echo"})])
    with pytest.raises(ValueError, match="echo must be"):
        chain.apply(_x(), seed=SEED)


def test_a_list_option_is_refused() -> None:
    with pytest.raises(TypeError, match="must be a number"):
        DegradationChain([ChainLink("complex_gaussian", 0.4, {"snr_max_db": [1.0]})])


def test_the_native_core_takes_two_or_three_item_links_and_refuses_the_rest() -> None:
    nat.DegradationChainCore([("complex_gaussian", 0.4), ("t2star_blur", 0.2, None)])
    with pytest.raises(ValueError, match="2 or 3|got 1 items|got 4 items"):
        nat.DegradationChainCore([("complex_gaussian",)])
    with pytest.raises(TypeError, match="must be a dict"):
        nat.DegradationChainCore([("complex_gaussian", 0.4, [1])])
