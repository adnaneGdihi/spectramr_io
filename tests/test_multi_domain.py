"""MultiDomainLoader against the Python balancers: the same batches in the same order with the
same keys, bit for bit, and the same calls on the per-domain loaders (their pass counters, hence
their shuffles, move identically). Every mode, three epochs so a restart is exercised."""

from __future__ import annotations

import pytest
import torch
from _multi_domain_support import (
    assert_parity,
    get_owner,
    loaders,
    native_build,
    owner_params,
    same,
)

CASES = {
    "rr_equal": ("round_robin", None, None, {"a": 3, "b": 3}),
    "rr_unequal": ("round_robin", None, None, {"a": 2, "b": 5}),
    "rr_weighted": ("round_robin", {"a": 1.0, "b": 3.0}, None, {"a": 2, "b": 2}),
    "rr_banker": ("round_robin", {"a": 0.5, "b": 2.5, "c": 1.5}, None, {"a": 2, "b": 4, "c": 3}),
    "rr_int_weights": ("round_robin", {"a": 1, "b": 2}, None, {"a": 3, "b": 1}),
    "rr_extra_weight_key": ("round_robin", {"a": 2.0, "zz": 9.0}, None, {"a": 2, "b": 2}),
    "rr_empty_weights": ("round_robin", {}, None, {"a": 2, "b": 3}),
    "stratified": ("stratified", None, None, {"a": 3, "b": 5}),
    "stratified_uniform": ("stratified", {"a": 2.0, "b": 2.0}, None, {"a": 4, "b": 2}),
    "concat_three": ("concat", None, None, {"a": 4, "b": 2, "c": 3}),
    "labelled": ("domain_labelled", None, None, {"synthetic": 3, "real": 1}),
    "labelled_target_longer": ("domain_labelled", None, None, {"synthetic": 2, "real": 5}),
    "labelled_uniform_weights": ("domain_labelled", {"s": 3, "r": 3}, None, {"s": 2, "r": 2}),
    "fed_1": ("federated_blocks", None, 1, {"a": 2, "b": 3, "c": 1}),
    "fed_2": ("federated_blocks", None, 2, {"a": 2, "b": 3}),
    "fed_3_uniform_weights": ("federated_blocks", {"a": 1.0, "b": 1.0}, 3, {"a": 1, "b": 2}),
}


@pytest.mark.parametrize("which", owner_params())
@pytest.mark.parametrize("shuffle", [False, True], ids=["ordered", "shuffled"])
@pytest.mark.parametrize("case", CASES)
def test_the_batch_sequence_is_the_owners(which, shuffle, case):
    owner = get_owner(which)
    strategy, weights, epochs_, spec = CASES[case]
    want, err = assert_parity(
        lambda ld: owner.build_balancer(ld, strategy, weights, epochs_),
        lambda ld: native_build(ld, strategy, weights, epochs_),
        spec,
        loader_kw={"shuffle": shuffle},
    )
    assert err is None and all(want)


def test_domain_labelled_merges_and_labels_per_sample():
    owner = get_owner("oracle")
    spec = {"synthetic": (2, {"bs": 2}), "real": (2, {"bs": 3})}
    want, _ = assert_parity(
        lambda ld: owner.build_balancer(ld, "domain_labelled"),
        lambda ld: native_build(ld, "domain_labelled"),
        spec,
    )
    batch = want[0][0]
    assert batch["input"].shape == (5, 1, 2, 2)
    assert batch["domain_label"].dtype == torch.float32
    assert batch["domain_label"].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert batch["meta"]["step"].shape == (5,) and len(batch["meta"]["path"]) == 5
    assert batch["tags"] == ["synthetic", 0, "real", 0]
    assert list(batch)[-1] == "domain_label"


def test_federated_tags_each_block_and_keeps_the_batch_keys_first():
    owner = get_owner("oracle")
    want, _ = assert_parity(
        lambda ld: owner.build_balancer(ld, "federated_blocks", None, 2),
        lambda ld: native_build(ld, "federated_blocks", None, 2),
        {"a": 2, "b": 3},
        n_epochs=1,
    )
    steps = want[0]
    assert [s["federated_client"] for s in steps] == ["a"] * 4 + ["b"] * 6
    assert [i for i, s in enumerate(steps) if s["federated_block_end"]] == [3, 9]
    assert list(steps[0])[-2:] == ["federated_client", "federated_block_end"]


def test_the_balancer_does_not_copy_a_round_robin_batch():
    served = list(native_build(loaders({"a": 1, "b": 1}, [])))
    assert [s["domain"] for s in served] == ["a", "b"]
    assert served[0]["batch"]["tags"] == ("a", 0)


@pytest.mark.parametrize("which", owner_params())
def test_attributes_and_lengths_match(which):
    owner = get_owner(which)
    for strategy, weights, epochs_, spec in CASES.values():
        log = []
        want = owner.build_balancer(loaders(spec, log), strategy, weights, epochs_)
        got = native_build(loaders(spec, log), strategy, weights, epochs_)
        assert len(got) == len(want)
        assert got.names == want.names and list(got.loaders) == list(want.loaders)
        assert got.per_domain_validation == getattr(want, "per_domain_validation", False)
        if strategy in ("round_robin", "stratified", "concat"):
            assert got.weights == want.weights
        if strategy == "round_robin":
            assert got.schedule == want._schedule
        if strategy == "federated_blocks":
            assert got.local_epochs == want.local_epochs
            assert got.client_sizes() == want.client_sizes()
            assert all(got.block_length(n) == want.block_length(n) for n in want.names)


def test_nothing_is_touched_until_the_first_batch_and_an_abandoned_epoch_costs_nothing():
    spec = {"a": 3, "b": 2}
    runs = []
    for build in (
        lambda ld: get_owner("oracle").build_balancer(ld, "round_robin"),
        native_build,
    ):
        log = []
        bal = build(loaders(spec, log, shuffle=True))
        it = iter(bal)
        assert log == []
        next(it)
        del it
        assert len(list(bal)) == 3 * 2
        runs.append(log)
    assert runs[0] == runs[1]


def test_a_finished_pass_stays_finished_and_close_releases_the_streams():
    log = []
    bal = native_build(loaders({"a": 1, "b": 1}, log), "stratified")
    it = iter(bal)
    assert len(list(it)) == 1 and next(iter(it), None) is None
    it2 = iter(bal)
    next(it2)
    it2.close()
    assert next(it2, None) is None


def test_same_is_strict_about_type_key_order_dtype_and_bits():
    base = {"x": torch.ones(2), "y": [1, 2]}
    same(base, {"x": torch.ones(2), "y": [1, 2]})
    for bad in (
        {"y": [1, 2], "x": torch.ones(2)},
        {"x": torch.ones(2, dtype=torch.float64), "y": [1, 2]},
        {"x": torch.ones(2).requires_grad_(False) * 2, "y": [1, 2]},
        {"x": torch.ones(2), "y": (1, 2)},
        {"x": torch.ones(2)},
    ):
        with pytest.raises(AssertionError):
            same(base, bad)
