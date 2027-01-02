"""``NormalizeTransform`` from ``sio``."""

from __future__ import annotations

import pytest
from _mri_physics import (
    GPU,
    alone_and_in_compose,
    assert_device_matches,
    rand,
    sio,
    subject,
    torch,
)

STEP = sio.NormalizeTransform(0.3, 1.7)


def _subject():
    return subject(input=rand(1, 8, 6, 2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32, torch.bool])
def test_a_tensor_of_any_shape(dtype):
    x = (rand(3, 4, 5) * 9).to(dtype).mT
    got = STEP(x)
    assert torch.equal(got, (x.to(got.dtype) - 0.3) / 1.7)
    assert got.dtype == (dtype if dtype.is_floating_point else torch.float32)


def test_a_subject():
    out = alone_and_in_compose(STEP, _subject)
    assert torch.equal(out["input"].data, STEP(_subject()["input"].data))


def test_what_the_kernel_does_not_take_is_refused():
    with pytest.raises(TypeError, match="float32 or float64"):
        STEP(torch.zeros(2, dtype=torch.complex64))
    with pytest.raises(ValueError, match="without autograd"):
        STEP(torch.zeros(2, requires_grad=True))


@GPU
def test_cuda_computes_the_hosts_bits():
    assert_device_matches(STEP, _subject, 0.0, ["input"])
    x = rand(3, 4, 5) * 9
    for given in (x, x.double(), x.int()):
        assert torch.equal(STEP(given.cuda()).cpu(), STEP(given))
