"""`SfcKeysCore` on CUDA samples: the tensors are read for dtype, shape and device only; the grid and
design matrix are built on the reference's device, the ids and field strength on the host, as the owner
does. No kernel: the keys are constants of at most `B * 64 * 64 * 2` elements."""

from __future__ import annotations

import pytest
import torch
from _sfc_keys_support import FLAGS, clone, native_stage, outcome, owner_apply, parity, samples

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
native = pytest.importorskip("spectramr_io")

NAMES = [n for n in samples() if n not in ("bare", "no_tensor")]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "flags", [set(FLAGS), set(FLAGS) - {"conformal_jacobian"}, {"cortex_flatten_grid"}]
)
def test_cuda_samples_match_the_owner_on_the_same_device(name, flags):
    parity(native, samples("cuda")[name], flags, default=3.0)


def test_the_devices_of_the_keys_are_the_owners():
    s = samples("cuda")["recon_f32_lists"]
    out = native_stage(native, set(FLAGS) - {"conformal_jacobian"}, 3.0)(clone(s))
    on = {
        k: out[k].device.type
        for k in ("cortex_flatten_grid", "design_matrix", "scanner_id", "site_id", "field_strength")
    }
    assert on == {
        "cortex_flatten_grid": "cuda",
        "design_matrix": "cuda",
        "scanner_id": "cpu",
        "site_id": "cpu",
        "field_strength": "cpu",
    }


def test_the_cuda_keys_equal_the_cpu_keys():
    flags = {"cortex_flatten_grid", "glm_design_matrix"}
    cuda = native_stage(native, flags)(clone(samples("cuda")["recon_f32_lists"]))
    cpu = native_stage(native, flags)(clone(samples("cpu")["recon_f32_lists"]))
    for key in ("cortex_flatten_grid", "design_matrix"):
        assert torch.equal(cuda[key].cpu(), cpu[key])


def test_a_cuda_scalar_reference_raises_the_owner_error():
    sample = {"input": torch.tensor(1.0, device="cuda")}
    got = outcome(lambda: native_stage(native, {"glm_design_matrix"})(dict(sample)))
    want = outcome(lambda: owner_apply(dict(sample), {"glm_design_matrix"}))
    assert got[0] == want[0] == "raise" and got[1:] == want[1:]


def test_the_cache_is_keyed_by_device():
    stage = native_stage(native, {"cortex_flatten_grid"})
    cpu = stage({"input": torch.zeros(2, 1, 8, 8)})["cortex_flatten_grid"]
    cuda = stage({"input": torch.zeros(2, 1, 8, 8, device="cuda")})["cortex_flatten_grid"]
    assert cpu.device.type == "cpu" and cuda.device.type == "cuda"
    assert stage({"input": torch.ones(2, 1, 8, 8, device="cuda")})["cortex_flatten_grid"] is cuda
    assert torch.equal(cuda.cpu(), cpu)
