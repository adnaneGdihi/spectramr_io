"""MultiDomainLoader on CUDA batches: `domain_labelled`'s concatenation is `torch.cat` on the
tensors' own device (no kernel of its own), every other mode hands the loaders' tensors through."""

from __future__ import annotations

import pytest
import torch
from _multi_domain_support import assert_parity, get_owner, loaders, native_build, outcome_of

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.mark.parametrize(
    "strategy,epochs_",
    [
        ("domain_labelled", None),
        ("stratified", None),
        ("round_robin", None),
        ("federated_blocks", 2),
    ],
)
@pytest.mark.parametrize("shuffle", [False, True])
def test_cuda_batches_match_the_owner_bit_for_bit(strategy, epochs_, shuffle):
    owner = get_owner("oracle")
    want, err = assert_parity(
        lambda ld: owner.build_balancer(ld, strategy, None, epochs_),
        lambda ld: native_build(ld, strategy, None, epochs_),
        {"a": 3, "b": (2, {"bs": 3})},
        loader_kw={"device": "cuda", "shuffle": shuffle},
    )
    assert err is None and want[0]


def test_the_merged_batch_lives_on_the_device_and_the_label_on_the_host():
    step = next(iter(native_build(loaders({"a": 1, "b": 1}, [], device="cuda"), "domain_labelled")))
    assert step["input"].device.type == "cuda" and step["kspace"].dtype == torch.complex64
    assert step["domain_label"].device.type == "cpu" and step["domain_label"].dtype == torch.float32


def test_the_cuda_merge_equals_the_cpu_merge():
    cuda = next(iter(native_build(loaders({"a": 1, "b": 1}, [], device="cuda"), "domain_labelled")))
    cpu = next(iter(native_build(loaders({"a": 1, "b": 1}, []), "domain_labelled")))
    for k, v in cpu.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(v, cuda[k].cpu()), k


def test_tensors_pass_through_every_other_mode_uncopied():
    batch = {"input": torch.ones(2, device="cuda")}

    class One:
        def __iter__(self):
            return iter([batch])

        def __len__(self):
            return 1

    rr = list(native_build({"a": One(), "b": One()}))
    assert rr[0]["batch"] is batch
    strat = list(native_build({"a": One(), "b": One()}, "stratified"))
    assert strat[0]["a"] is batch
    fed = list(native_build({"a": One(), "b": One()}, "federated_blocks", None, 1))
    assert fed[0]["input"] is batch["input"]


def test_a_cross_device_merge_fails_as_the_owner_does():
    class On:
        def __init__(self, device):
            self.b = {"input": torch.ones(2, 1, device=device)}

        def __iter__(self):
            return iter([self.b])

        def __len__(self):
            return 1

    ld = {"a": On("cuda"), "b": On("cpu")}
    owner = get_owner("oracle")
    want = outcome_of(lambda: list(owner.build_balancer(ld, "domain_labelled")))
    got = outcome_of(lambda: list(native_build(ld, "domain_labelled")))
    assert want[0] == "err" and got == want
