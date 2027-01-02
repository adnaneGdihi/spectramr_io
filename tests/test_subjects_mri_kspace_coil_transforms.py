"""``CoilCombineTransform`` and ``ComplexToRealTransform`` on a simulated scan."""

from __future__ import annotations

import pytest
from _mri_coil_cases import C, H, W, centred_fft, coil_subject, interleaved, sio, torch, truth


def test_sense_with_the_true_maps_gives_the_object():
    out = sio.Compose([sio.CoilCombineTransform("sense")])(coil_subject())
    for key in ("target", "kspace"):
        want = interleaved(centred_fft(truth()))
        torch.testing.assert_close(out[key].data, want, atol=2e-5, rtol=0)
    assert out["input"].data.shape == (2, H, W, 2)


def test_rss_image_gives_the_magnitude_of_the_object():
    got = sio.CoilCombineTransform("rss_image", keys=["target"])(coil_subject())["target"].data
    torch.testing.assert_close(got.abs(), truth().abs(), atol=2e-5, rtol=0)


@pytest.mark.parametrize("interleave", [True, False])
def test_complex_coils_become_real_channels(interleave):
    raw = coil_subject()
    z = raw["input"].data
    got = sio.ComplexToRealTransform(interleave=interleave)(raw)["input"].data
    want = interleaved(z) if interleave else torch.cat([z.real, z.imag])
    assert got.shape[0] == 2 * C and torch.equal(got, want)


def test_complex128_narrows_unless_a_subclass_keeps_it():
    class Wide(sio.ComplexToRealTransform):
        _plane_stage = "ComplexToRealTransform"
        _interleaved_dtype = "source"

    for cls, dtype in ((sio.ComplexToRealTransform, torch.float32), (Wide, torch.float64)):
        raw = coil_subject()
        raw["input"].set_data(raw["input"].data.to(torch.complex128))
        assert sio.Compose([cls(keys=["input"])])(raw)["input"].data.dtype == dtype


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"channel_groups": 0}, "channel_groups"),
        ({"method": "rss", "channel_groups": 2}, "channel_groups"),
    ],
)
def test_a_bad_option_is_refused_at_construction(kw, match):
    with pytest.raises(ValueError, match=match):
        sio.CoilCombineTransform(**kw)


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="mean"):
        sio.CoilCombineTransform("mean")(coil_subject())


def test_sense_without_maps_is_refused():
    with pytest.raises(ValueError, match="sensitivity_complex"):
        sio.CoilCombineTransform("sense")(coil_subject(maps=False))
