"""``AcquiredMeasurement``: the mask is the acquired lines of the subject's own k-space."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image, kspace


@pytest.mark.parametrize("axis", [-1, -2])
def test_the_mask_is_the_acquired_lines(axis):
    k = kspace(acquired=slice(0, None, 3)).data
    if axis == -2:
        k = k.transpose(1, 2).contiguous()
    out = sio.AcquiredMeasurement(axis)(sio.Subject(kspace=sio.ScalarImage(tensor=k)))
    lines = (k.abs().sum(0) > 0).any(dim=1 if axis == -2 else 0)
    want = lines[:, None] if axis == -2 else lines[None]
    assert torch.equal(out["mask"].data[0].bool(), want.expand(k.shape[1:]))
    assert torch.equal(out["input"].data, k) and torch.equal(out["measured_kspace"].data, k)


def test_it_states_what_it_did():
    stage = sio.AcquiredMeasurement(-1)
    assert stage.applied_record()["phase_encode_axis"] == "-1"
    assert repr(stage) == "AcquiredMeasurement(phase_encode_axis=-1)"


def test_refusals():
    for axis in (0, None):
        with pytest.raises(ValueError, match="phase_encode_axis"):
            sio.AcquiredMeasurement(axis)
    with pytest.raises(ValueError, match="carries none"):
        sio.AcquiredMeasurement(-1)(sio.Subject(image=image()))
