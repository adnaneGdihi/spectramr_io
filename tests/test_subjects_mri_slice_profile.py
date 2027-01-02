"""``SliceProfileTransform``: the thick-slice blur, its decimation and its refusals."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import pair


def test_a_thick_slice_repeats_every_second_plane_of_the_blur():
    s = pair((1, 4, 4, 12))  # planes 2 mm apart
    blurred = sio.SliceProfileTransform(slice_thickness_mm=4.0, decimate=False)(s)
    out = sio.SliceProfileTransform(slice_thickness_mm=4.0)(s)
    kept = blurred["input"].data[..., ::2]
    assert torch.equal(out["input"].data, kept.repeat_interleave(2, dim=-1))
    assert not torch.equal(blurred["input"].data, s["input"].data)
    assert (out["slice_profile_ratio"], out["slice_profile_z_axis"]) == (2, 3)


def test_the_longer_kernel_of_shinnar_le_roux_is_fixed():
    assert sio.SliceProfileTransform("shinnar_le_roux", kernel_length=5).kernel_length == 33


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"profile": "box"}, "profile must be one of"),
        ({"slice_thickness_mm": 0.0}, "slice_thickness_mm must be > 0"),
        ({"kernel_length": 4}, "kernel_length must be odd"),
    ],
)
def test_a_bad_option_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        sio.SliceProfileTransform(**options)
