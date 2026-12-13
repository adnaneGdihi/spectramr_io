"""MultiDomainLoader's refusals, exhaustion and restart edge cases, the per-site validation chain,
the DDP rank split and the planted violations, each against the Python balancers."""

from __future__ import annotations

import collections.abc
import copy

import pytest
import spectramr_io as native
import torch
from _multi_domain_support import (
    FakeLoader,
    assert_parity,
    epochs,
    get_owner,
    loaders,
    native_build,
    owner_params,
    same,
)
from _multi_domain_support import (
    outcome_of as outcome,
)
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class Lit:
    """A loader serving the given batches."""

    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def lit(**kw):
    return {k: Lit(v) for k, v in kw.items()}


def sized(*lens):
    return {n: Lit([{"x": torch.zeros(1)}] * k) for n, k in zip("abcdef", lens, strict=False)}


BAD_BUILDS = {
    "one_loader": (sized(2), "round_robin", None, None),
    "unknown_strategy": (sized(1, 1), "nope", None, None),
    "unknown_with_epochs": (sized(1, 1), "nope", None, 2),
    "epochs_on_round_robin": (sized(1, 1), "round_robin", None, 2),
    "epochs_on_labelled": (sized(1, 1), "domain_labelled", None, 1),
    "stratified_weights": (sized(1, 1), "stratified", {"a": 1.0, "b": 3.0}, None),
    "concat_weights": (sized(1, 1), "concat", {"a": 1.0, "b": 3.0}, None),
    "labelled_three": (sized(1, 1, 1), "domain_labelled", None, None),
    "labelled_one": (sized(1), "domain_labelled", None, None),
    "labelled_weights": (sized(1, 1), "domain_labelled", {"a": 1.0, "b": 3.0}, None),
    "fed_weights": (sized(1, 1), "federated_blocks", {"a": 1.0, "b": 3.0}, 1),
    "fed_weights_before_epochs": (sized(1, 1), "federated_blocks", {"a": 1.0, "b": 3.0}, None),
    "fed_no_epochs": (sized(1, 1), "federated_blocks", None, None),
    "fed_one_client": (sized(1), "federated_blocks", None, 1),
    "fed_zero_epochs": (sized(1, 1), "federated_blocks", None, 0),
    "fed_negative_epochs": (sized(1, 1), "federated_blocks", None, -3),
    "fed_empty_client": (sized(2, 0), "federated_blocks", None, 1),
    "fed_quoted_name": ({"it's": Lit([{}]), "b": Lit([])}, "federated_blocks", None, 1),
    "rr_nan": (sized(1, 1), "round_robin", {"a": float("nan")}, None),
    "rr_inf": (sized(1, 1), "round_robin", {"b": float("inf")}, None),
    "rr_nan_first_uniform_check": (sized(1, 1), "stratified", {"a": float("nan")}, None),
}


@pytest.mark.parametrize("which", owner_params())
@pytest.mark.parametrize("case", BAD_BUILDS)
def test_refusals_carry_the_owners_class_and_words_in_its_order(which, case):
    owner = get_owner(which)
    ld, strategy, weights, epochs_ = BAD_BUILDS[case]
    want = outcome(lambda: owner.build_balancer(ld, strategy, weights, epochs_))
    got = outcome(lambda: native_build(ld, strategy, weights, epochs_))
    assert want[0] == "err"
    assert got == want


def test_the_default_strategy_is_round_robin_and_a_loader_needs_no_len_until_asked():
    class NoLen:
        def __iter__(self):
            return iter([1])

    bal = native.MultiDomainLoader({"a": NoLen(), "b": NoLen()})
    assert bal.strategy == "round_robin"
    with pytest.raises(TypeError):
        len(bal)


EDGES = {
    "rr_empty_domain": ("round_robin", {"a": 0, "b": 2}),
    "rr_all_empty": ("round_robin", {"a": 0, "b": 0}),
    "rr_len_longer_than_served": ("round_robin", {"a": (4, {"actual": 2}), "b": 2}),
    "rr_len_shorter_than_served": ("round_robin", {"a": (1, {"actual": 3}), "b": 3}),
    "rr_nothing_served": ("round_robin", {"a": (2, {"actual": 0}), "b": 2}),
    "strat_short_loader": ("stratified", {"a": 3, "b": (3, {"actual": 1})}),
    "strat_long_loader": ("stratified", {"a": (2, {"actual": 5}), "b": 3}),
    "strat_empty": ("stratified", {"a": 0, "b": 3}),
    "labelled_empty_source": ("domain_labelled", {"s": 0, "t": 2}),
    "labelled_empty_target": ("domain_labelled", {"s": 2, "t": 0}),
    "labelled_len_lies": ("domain_labelled", {"s": (1, {"actual": 3}), "t": 2}),
    "fed_serves_more_than_len": ("federated_blocks", {"a": (2, {"actual": 3}), "b": 2}),
    "fed_serves_less_than_len": ("federated_blocks", {"a": (3, {"actual": 1}), "b": 2}),
    "fed_serves_nothing": ("federated_blocks", {"a": (2, {"actual": 0}), "b": 2}),
}


@pytest.mark.parametrize("which", owner_params())
@pytest.mark.parametrize("shuffle", [False, True], ids=["ordered", "shuffled"])
@pytest.mark.parametrize("case", EDGES)
def test_exhaustion_and_restart_follow_the_owner(which, shuffle, case):
    owner = get_owner(which)
    strategy, spec = EDGES[case]
    epochs_ = 2 if strategy == "federated_blocks" else None
    _, err = assert_parity(
        lambda ld: owner.build_balancer(ld, strategy, None, epochs_),
        lambda ld: native_build(ld, strategy, None, epochs_),
        spec,
        loader_kw={"shuffle": shuffle},
        # A loader that cannot restart ends the owner's generator with its own RuntimeError text.
        same_message=False,
    )
    assert err is None or isinstance(err, RuntimeError)


class _Map:
    """A Mapping that is not a dict."""

    def __init__(self):
        self.d = {"a": torch.ones(1)}

    def __iter__(self):
        return iter(self.d)

    def __getitem__(self, k):
        return self.d[k]

    def __len__(self):
        return 1


collections.abc.Mapping.register(_Map)


BATCH = {"x": torch.arange(4.0).reshape(2, 2), "meta": {"p": ["u", "v"], "n": torch.arange(2)}}


def _with(**kw):
    return {**copy.deepcopy(BATCH), **kw}


MERGE_CASES = {
    "key_mismatch": lit(a=[_with(extra=torch.zeros(2))], b=[_with()]),
    "nested_mismatch": lit(
        a=[{"x": torch.zeros(2), "m": {"p": 1, "q": 2}}], b=[{"x": torch.zeros(2), "m": {"p": 1}}]
    ),
    "already_labelled": lit(a=[_with(domain_label=torch.zeros(2))], b=[_with()]),
    "target_labelled": lit(a=[_with()], b=[_with(domain_label=torch.zeros(2))]),
    "no_tensor": lit(a=[{"k": "v"}], b=[{"k": "w"}]),
    "scalar_only": lit(a=[{"k": torch.tensor(1.0)}], b=[{"k": torch.tensor(1.0)}]),
    "not_a_dict": lit(a=[torch.zeros(2)], b=[torch.zeros(2)]),
    "bad_leaf": lit(a=[_with(z=1.5)], b=[_with(z=2.5)]),
    "tuple_and_list": lit(a=[_with(t=(1, 2))], b=[_with(t=[3])]),
    "tuple_leaf": lit(a=[_with(t=(1, 2))], b=[_with(t=(3,))]),
    "dtype_mix": lit(
        a=[_with(x=torch.zeros(2, 2))], b=[_with(x=torch.zeros(2, 2, dtype=torch.float64))]
    ),
    "shape_mismatch": lit(a=[_with(x=torch.zeros(2, 2))], b=[_with(x=torch.zeros(2, 3))]),
    "zero_d_beside_batched": lit(a=[_with(s=torch.tensor(1.0))], b=[_with(s=torch.tensor(2.0))]),
    "mapping_not_dict": lit(
        a=[{"x": torch.zeros(2), "m": _Map()}], b=[{"x": torch.zeros(2), "m": _Map()}]
    ),
    "dotted_key": lit(
        a=[{"x": torch.zeros(2), ".k": {"p": 1}}], b=[{"x": torch.zeros(2), ".k": {"p": 1.5}}]
    ),
}


@pytest.mark.parametrize("which", owner_params())
@pytest.mark.parametrize("case", MERGE_CASES)
def test_domain_labelled_merge_and_its_refusals_are_the_owners(which, case):
    owner = get_owner(which)
    ld = MERGE_CASES[case]

    def run(build):
        def go():
            return list(build(ld))

        return outcome(go)

    want = run(lambda ld: owner.build_balancer(ld, "domain_labelled"))
    got = run(lambda ld: native_build(ld, "domain_labelled"))
    assert want[0] == got[0], (want, got)
    if want[0] == "err":
        assert got == want
    else:
        for x, y in zip(want[1], got[1], strict=True):
            same(x, y)


@pytest.mark.parametrize("which", owner_params())
def test_federated_refuses_a_batch_that_is_not_a_dict(which):
    owner = get_owner(which)
    ld = {
        k: DataLoader(torch.utils.data.TensorDataset(torch.zeros(2, 1)), batch_size=1) for k in "ab"
    }
    want = outcome(lambda: list(owner.build_balancer(ld, "federated_blocks", None, 1)))
    got = outcome(lambda: list(native_build(ld, "federated_blocks", None, 1)))
    assert want[:2] == ("err", TypeError) and got == want


@pytest.mark.parametrize("which", owner_params())
def test_federated_tag_overrides_a_batch_key_in_place(which):
    owner = get_owner(which)
    ld = {k: Lit([{"federated_client": 7, "x": torch.zeros(1)}]) for k in "ab"}
    want = list(owner.build_balancer(ld, "federated_blocks", None, 1))
    got = list(native_build(ld, "federated_blocks", None, 1))
    assert list(want[0]) == ["federated_client", "x", "federated_block_end"]
    for x, y in zip(want, got, strict=True):
        same(x, y)


CHAINS = {
    "three_sites": {"a": 2, "b": 0, "c": 3},
    "one_site": {"a": 2},
    "all_empty": {"a": 0, "b": 0},
}


def _chain_run(make, spec, shuffle):
    log = []
    ld = loaders(spec, log, shuffle=shuffle)
    chain = make(ld)
    chain.on_site = lambda name: log.append(("site", name))
    served = []
    for _ in range(2):
        for batch in chain:
            log.append(("batch", batch["tags"]))
            served.append(batch)
    return served, log, len(chain)


@pytest.mark.parametrize("which", owner_params())
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("case", CHAINS)
def test_chained_announces_a_site_before_its_first_loader_pass(which, shuffle, case):
    owner = get_owner(which)
    want = _chain_run(owner.Chained, CHAINS[case], shuffle)
    got = _chain_run(native.ChainedDomainLoader, CHAINS[case], shuffle)
    assert got[1] == want[1] and got[2] == want[2]
    for x, y in zip(want[0], got[0], strict=True):
        same(x, y)
    sites = [e for e in want[1] if e[0] == "site"]
    assert len(sites) == 2 * len(CHAINS[case])
    first = want[1].index(("site", "a"))
    assert want[1][first + 1] == ("iter", "a", 0)


@pytest.mark.parametrize("which", owner_params())
def test_chained_needs_an_on_site_consumer_when_iteration_starts(which):
    owner = get_owner(which)
    chain, mine = owner.Chained(sized(1, 1)), native.ChainedDomainLoader(sized(1, 1))
    iter(chain), iter(mine)  # building the iterator is not iterating it
    want, got = outcome(lambda: next(iter(chain))), outcome(lambda: next(iter(mine)))
    assert want[:2] == ("err", RuntimeError) and got == want
    mine.on_site = lambda name: None
    assert mine.on_site is not None and len(list(mine)) == 2
    mine.on_site = None
    assert outcome(lambda: next(iter(mine))) == want
    assert outcome(lambda: owner.Chained({})) == outcome(lambda: native.ChainedDomainLoader({}))


class _Rows(Dataset):
    def __init__(self, n, tag):
        self.n, self.tag = n, tag

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        v = float(self.tag * 1000 + i)
        return {"input": torch.full((1, 2), v), "target": torch.full((1, 2), -v)}


def _rank_loaders(world, rank, sizes, bs=2):
    out = {}
    for k, (name, n) in enumerate(sizes.items()):
        ds = _Rows(n, k)
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=3 + k)
        out[name] = DataLoader(ds, batch_size=bs, sampler=sampler)
    return out


DDP_MODES = [
    ("round_robin", {"a": 1.0, "b": 2.0}, None),
    ("stratified", None, None),
    ("domain_labelled", None, None),
    ("federated_blocks", None, 2),
]


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("mode", DDP_MODES, ids=[m[0] for m in DDP_MODES])
def test_each_rank_balances_its_own_shard_as_the_owner_does(world, mode):
    strategy, weights, epochs_ = mode
    sizes = {"a": 11, "b": 7}
    owner = get_owner("oracle")
    lengths = []
    for rank in range(world):
        want_b = owner.build_balancer(_rank_loaders(world, rank, sizes), strategy, weights, epochs_)
        got_b = native_build(_rank_loaders(world, rank, sizes), strategy, weights, epochs_)
        assert len(got_b) == len(want_b)
        lengths.append(len(got_b))
        for _epoch in range(2):
            want, got = list(want_b), list(got_b)
            assert len(want) == len(got) == len(want_b)
            for x, y in zip(want, got, strict=True):
                same(x, y)
    # DistributedSampler pads every shard to one length, so every rank takes the same number of steps.
    assert len(set(lengths)) == 1
    assert all(lengths)


def _served(strategy, spec, weights=None, epochs_=None, swap=False, **kw):
    log = []
    ld = loaders(spec, log, **kw)
    if swap:
        ld = dict(reversed(list(ld.items())))
    return list(native_build(ld, strategy, weights, epochs_))


def _in_batches(fn):
    """Apply `fn` to every batch dict (one holding 'input') inside each served step."""

    def walk(x):
        if isinstance(x, dict) and "input" in x:
            return fn(x)
        return {k: walk(v) for k, v in x.items()} if isinstance(x, dict) else x

    return lambda steps: [walk(s) for s in steps]


MUTANTS = {
    "swapped_step_order": lambda s: [s[1], s[0], *s[2:]],
    "dropped_step": lambda s: s[:-1],
    "extra_step": lambda s: [*s, s[-1]],
    "dropped_key": _in_batches(lambda b: {k: v for k, v in b.items() if k != "kspace"}),
    "reordered_keys": _in_batches(lambda b: dict(reversed(list(b.items())))),
    "perturbed_bit": _in_batches(
        lambda b: {**b, "input": torch.nextafter(b["input"], torch.full_like(b["input"], 1e9))}
    ),
    "widened_dtype": _in_batches(lambda b: {**b, "input": b["input"].double()}),
    "stale_path": _in_batches(lambda b: {**b, "meta": {**b["meta"], "path": ["x"]}}),
}
MODES = [
    ("stratified", None),
    ("domain_labelled", None),
    ("federated_blocks", 1),
    ("round_robin", None),
]


@pytest.mark.parametrize("mutant", MUTANTS)
@pytest.mark.parametrize("mode", MODES, ids=[m[0] for m in MODES])
def test_planted_violations_are_caught_by_the_comparator(mutant, mode):
    strategy, epochs_ = mode
    spec = {"a": 2, "b": 2}
    want = list(get_owner("oracle").build_balancer(loaders(spec, []), strategy, None, epochs_))
    got = _served(strategy, spec, None, epochs_)
    for x, y in zip(want, got, strict=True):
        same(x, y)  # unmutated, the stream passes
    bad = MUTANTS[mutant](got)
    with pytest.raises(AssertionError):
        assert len(bad) == len(want)
        for x, y in zip(want, bad, strict=True):
            same(x, y)


@pytest.mark.parametrize("strategy", ["round_robin", "stratified", "domain_labelled"])
def test_declaring_the_domains_in_the_other_order_is_visible(strategy):
    spec = {"a": 2, "b": 2}
    straight = _served(strategy, spec)
    swapped = _served(strategy, spec, swap=True)
    with pytest.raises(AssertionError):
        for x, y in zip(straight, swapped, strict=True):
            same(x, y)


def test_a_loader_that_serves_the_wrong_pass_is_visible_in_the_call_log():
    spec = {"a": 3, "b": 1}
    want = epochs(lambda ld: get_owner("oracle").build_balancer(ld, "round_robin"), spec)[2]
    got = epochs(native_build, spec)[2]
    assert want == got
    eager = [e for e in want if e[0] != "iter"] + [e for e in want if e[0] == "iter"]
    assert eager != want


def test_fake_loader_is_a_plane_loader_in_the_ways_the_balancers_use():
    log = []
    ld = FakeLoader("a", 0, 2, log)
    assert len(ld) == 2 and [len(list(ld)) for _ in range(2)] == [2, 2] and ld.passes == 2
