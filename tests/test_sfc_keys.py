"""`SfcKeysCore` against the owner's `SFCConformalFMRIKeysWrapper`: every flag combination on synthetic
samples gives the same keys, order, dtypes, shapes and bytes, or the same exception; the jacobian raise,
the option refusals and planted violations (a wrong modulus, default or a one-ulp grid must fail)."""

from __future__ import annotations

import itertools
import pickle

import pytest
import torch
from _sfc_keys_support import (
    CONFORMAL,
    FLAGS,
    clone,
    native_stage,
    outcome,
    owner_apply,
    parity,
    same,
    samples,
)

native = pytest.importorskip("spectramr_io")
owner_mod = pytest.importorskip("spectramr.data.transforms.sfc_conformal_fmri_keys")

COMBOS = [set(c) for r in range(len(FLAGS) + 1) for c in itertools.combinations(FLAGS, r)]
NAMES = list(samples())


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "flags", COMBOS, ids=lambda f: "+".join(sorted(x[:4] for x in f)) or "none"
)
def test_every_flag_combination_matches_the_owner(name, flags):
    parity(native, samples()[name], flags, default=3.0)


@pytest.mark.parametrize("default", [None, 0.3, 3, 1e39, float("nan")])
@pytest.mark.parametrize("n", [32, 9, 0, 33])
@pytest.mark.parametrize(
    "name", ["recon_f32_lists", "target_only_falsy_first", "bare", "no_tensor"]
)
def test_default_and_regressor_length_match_the_owner(name, default, n):
    parity(
        native, samples()[name], {"field_strength", "glm_design_matrix", "scanner_id"}, default, n
    )


def test_a_real_sample_gets_the_documented_keys_and_dtypes():
    out = native_stage(native, set(FLAGS) - {"conformal_jacobian"}, 3.0)(
        samples()["recon_f32_lists"]
    )
    assert out["scanner_id"].dtype == torch.int64 and out["scanner_id"].tolist() == [299, 961]
    assert out["cortex_flatten_grid"].shape == (2, 64, 64, 2) and out["design_matrix"].shape == (
        2,
        32,
    )
    assert out["field_strength"].dtype == torch.float32 and out["field_strength"].tolist() == [
        1.5,
        3.0,
    ]


def test_the_sample_is_changed_in_place_and_returned():
    s = clone(samples()["recon_f32_lists"])
    assert native_stage(native, {"scanner_id"})(s) is s and "scanner_id" in s


def test_the_jacobian_is_never_fabricated():
    s = samples()["recon_f32_lists"]
    kind, exc, msg = outcome(
        lambda: native_stage(native, {"conformal_jacobian", "scanner_id"})(clone(s))
    )
    assert (kind, exc) == ("raise", ValueError) and "_conformal_jacobian_override" in msg
    assert parity(native, s, {"conformal_jacobian"})[0] == "raise"
    kept = clone(s)
    assert outcome(lambda: native_stage(native, {"conformal_jacobian"})(kept))[0] == "raise"
    assert list(kept) == list(s), "a raise writes nothing"
    over = parity(native, samples()["jacobian_override"], {"conformal_jacobian"})[1]
    assert over["conformal_jacobian"] is not None


def test_an_override_is_assigned_as_the_same_tensor():
    s = clone(samples()["jacobian_override"])
    out = native_stage(native, {"conformal_jacobian"})(s)
    assert out["conformal_jacobian"] is s["_conformal_jacobian_override"]


@pytest.mark.parametrize("bad", [{"expose_scanner_id": True}, {"nope": 1}, {"site": True}])
def test_an_unknown_option_raises_by_name(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        native.SfcKeysCore(**bad)


def test_a_mistyped_or_negative_option_raises():
    with pytest.raises(TypeError, match="scanner_id"):
        native.SfcKeysCore(scanner_id="yes")
    with pytest.raises(TypeError):
        native.SfcKeysCore(field_strength_default="3T")
    with pytest.raises(ValueError, match="glm_design_n_timepoints"):
        native.SfcKeysCore(glm_design_n_timepoints=-1)


def test_the_options_are_stamped_and_pickle():
    core = native_stage(native, {"site_id", "field_strength"}, 1.5, 8)
    want = {
        **{k: k in {"site_id", "field_strength"} for k in FLAGS},
        "field_strength_default": 1.5,
        "glm_design_n_timepoints": 8,
        **dict.fromkeys(CONFORMAL, None),
    }
    assert core.options() == want
    assert pickle.loads(pickle.dumps(core)).options() == want


def test_unsupported_inputs_are_refused_not_defaulted():
    half = {"input": torch.zeros(1, 4, 4, dtype=torch.float16)}
    for key in ("cortex_flatten_grid", "glm_design_matrix"):
        with pytest.raises(NotImplementedError, match="float16"):
            native_stage(native, {key})(clone(half))
    with pytest.raises(TypeError):
        native_stage(native, {"scanner_id"})({"scanner": [["nested"]], "input": torch.zeros(1, 2)})
    with pytest.raises(TypeError):
        native_stage(native, {"field_strength"})({"field_strength": ["1.5"]})
    with pytest.raises(TypeError):
        native_stage(native, {"scanner_id"})({"scanner": torch.ones(1)})


def test_a_scalar_reference_raises_the_owner_index_error():
    parity(native, {"input": torch.tensor(1.0)}, {"scanner_id"})
    parity(native, {"input": torch.tensor(1.0)}, {"cortex_flatten_grid"})


# --- planted violations: a checker that cannot fail is not a checker -------------------------------


def _agrees(sample, flags, default=None, want=None):
    want = want if want is not None else owner_apply(clone(sample), flags, default)
    same(native_stage(native, flags, default)(clone(sample)), want)


def test_a_wrong_hash_modulus_in_the_owner_is_caught(monkeypatch):
    s = samples()["recon_f32_lists"]
    _agrees(s, {"scanner_id"})
    monkeypatch.setattr(owner_mod, "_SCANNER_ID_MODULUS", 1024)
    with pytest.raises(AssertionError):
        _agrees(s, {"scanner_id"})


def test_a_wrong_default_is_caught():
    s = samples()["bare"]
    _agrees(s, {"scanner_id", "site_id"})
    wrong = clone(s)
    owner_mod.attach_scanner_id(wrong, default_id=1)
    want = owner_apply(clone(s), {"scanner_id"})
    want["scanner_id"] = wrong["scanner_id"]
    with pytest.raises(AssertionError):
        _agrees(s, {"scanner_id"}, want=want)
    with pytest.raises(AssertionError):
        _agrees(s, {"field_strength"}, 3.0, want=owner_apply(clone(s), {"field_strength"}, 3.1))


def test_a_one_ulp_grid_and_a_wrong_design_are_caught():
    s = samples()["recon_f32_lists"]
    flags = {"cortex_flatten_grid", "glm_design_matrix"}
    want = owner_apply(clone(s), flags)
    _agrees(s, flags, want=want)
    nudged = dict(
        want, cortex_flatten_grid=torch.nextafter(want["cortex_flatten_grid"], torch.full((), 9.0))
    )
    with pytest.raises(AssertionError):
        _agrees(s, flags, want=nudged)
    shifted = dict(want, design_matrix=want["design_matrix"].roll(1, dims=1))
    with pytest.raises(AssertionError):
        _agrees(s, flags, want=shifted)
    with pytest.raises(AssertionError):
        _agrees(s, flags, want=dict(want, design_matrix=want["design_matrix"].double()))
