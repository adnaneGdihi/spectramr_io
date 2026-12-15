"""The block-per-matrix CUDA basis of SVDCoilCompressionOnInput: bitwise the host stage on
shapes the small cases of `test_stage_cuda_coil_stages.py` do not reach."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
import torch
from test_stage_cuda_coil_stages import GPU, B, _assert_bitwise, _c, _host_and_device


@GPU
@pytest.mark.parametrize("c", [8, 33])
@pytest.mark.parametrize("solver", ["svd", "eigh"])
def test_svd_compression_block_basis_is_bitwise_the_host(c, solver) -> None:
    """2.25 Gram leaves per slice, a zero coil 0 (the reduction's scale == 0 step), a second
    zero coil on one item, and 33 coils, one more than the block keeps in shared memory."""
    from spectramr.data.plane.project.svd_coil_compression import SVDCoilCompressionOnInput

    x = _c((B, c, 72, 64, 2), 3)
    x[:, 0] = 0
    x[1, c - 1] = 0
    stage = SVDCoilCompressionOnInput(num_virtual_coils=5, calibration_lines=None,
                                      basis_solver=solver)  # fmt: skip
    _assert_bitwise(*_host_and_device("SVDCoilCompressionOnInput", stage, {"input": x}))


def _flip_last_bit(t):
    r = torch.view_as_real(t).clone() if t.is_complex() else t.clone()
    w = r.view(torch.int32 if r.element_size() == 4 else torch.int64)
    w.view(-1)[1] ^= 1
    return torch.view_as_complex(r) if t.is_complex() else r


def _neg_zero(t):
    t = t.clone()
    t.view(-1)[0] = -0.0
    return t


def _nan_payload(t):
    return t.view(torch.int32).bitwise_xor(1).view(torch.float32)


# Every way a device result can differ from the host's: one ulp, a signed zero (equal by value),
# another NaN payload (unequal to itself by value), a dtype, a shape, a key, a stamp.
PLANTS = {
    "one_ulp_complex": lambda d: d | {"input": {"data": _flip_last_bit(d["input"]["data"])}},
    "one_ulp_real": lambda d: d | {"energy": _flip_last_bit(d["energy"])},
    "negative_zero": lambda d: d | {"energy": _neg_zero(d["energy"])},
    "nan_payload": lambda d: d | {"nan": _nan_payload(d["nan"])},
    "dtype": lambda d: d | {"energy": d["energy"].double()},
    "shape": lambda d: d | {"energy": d["energy"][:, :-1]},
    "missing_key": lambda d: {k: v for k, v in d.items() if k != "energy"},
    "extra_key": lambda d: d | {"spare": 1},
    "stamp": lambda d: d | {"stamp": d["stamp"] + ";x"},
}


def _pair():
    g = torch.Generator().manual_seed(5)
    x = torch.complex(torch.randn((2, 4, 3), generator=g), torch.randn((2, 4, 3), generator=g))
    want = {"input": x, "energy": torch.zeros((2, 4)), "nan": torch.full((3,), float("nan")),
            "stamp": "svd_on_input;num_virtual_coils=4;calibration_lines=None"}  # fmt: skip
    dev = {"input": {"data": x.clone()}, "energy": want["energy"].clone(),
           "nan": want["nan"].clone(), "stamp": want["stamp"]}  # fmt: skip
    return want, dev


def test_the_bitwise_check_passes_an_identical_result() -> None:
    _assert_bitwise(*_pair())


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_the_bitwise_check_turns_red_on_each_planted_difference(plant) -> None:
    want, dev = _pair()
    with pytest.raises(AssertionError):
        _assert_bitwise(want, PLANTS[plant](dev))
