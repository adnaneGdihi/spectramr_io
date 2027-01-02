"""The homomorphic bias field stages: the split adds up, and smooth shading goes away."""

from __future__ import annotations

import pytest
from _mri_coil_cases import H, W, image_subject, sio, torch


def test_the_split_adds_up_to_the_logarithm():
    raw = image_subject()
    stage = sio.HomomorphicBiasFieldDecomposition(image_key="input", epsilon=1e-3)
    out = sio.Compose([stage])(raw)
    total = out["log_bias"].data + out["log_anatomy"].data
    torch.testing.assert_close(total, (raw["input"].data.abs() + 1e-3).log(), atol=1e-5, rtol=0)
    assert torch.equal(out["input"].data, raw["input"].data)


def test_a_disabled_split_adds_nothing():
    out = sio.HomomorphicBiasFieldDecomposition(image_key="input", enabled=False)(image_subject())
    assert "log_bias" not in out


def test_the_correction_flattens_a_smooth_shading():
    shade = torch.linspace(0.5, 2.0, H)[None, :, None, None].expand(1, H, W, 2).contiguous()
    out = sio.HomomorphicBiasFieldCorrection()(
        sio.Subject(input=sio.ScalarImage(tensor=shade.clone()))
    )
    got = out["input"].data
    assert got.std() / got.mean() < 0.5 * shade.std() / shade.mean()
    torch.testing.assert_close(got * out["input_log_bias"].data.exp(), shade, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    ("name", "kw"),
    [
        ("HomomorphicBiasFieldDecomposition", {"smoothness": 0}),
        ("HomomorphicBiasFieldDecomposition", {"kernel_size": 4}),
        ("HomomorphicBiasFieldCorrection", {"kernel_size": 6}),
        ("HomomorphicBiasFieldCorrection", {"foreground_fraction": 1.0}),
    ],
)
def test_a_bad_option_is_refused_at_construction(name, kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        getattr(sio, name)(**kw)


@pytest.mark.parametrize(
    "name", ["HomomorphicBiasFieldDecomposition", "HomomorphicBiasFieldCorrection"]
)
def test_an_absent_image_is_refused(name):
    with pytest.raises(KeyError, match="absent"):
        getattr(sio, name)(image_key="absent")(image_subject())
