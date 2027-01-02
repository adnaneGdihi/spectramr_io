"""``ForegroundMaskExtractor``: the mask file beside the image first, then the threshold."""

from __future__ import annotations

import pytest
from _mri_coil_cases import image_subject, sio, torch


def _on_disk(tmp_path, suffix=None):
    image = image_subject()["input"]
    image.save(tmp_path / "sub.nii.gz")
    if suffix:
        mask = torch.zeros(image.shape)
        mask[:, 3:9] = 1
        sio.LabelMap(tensor=mask, affine=image.affine).save(tmp_path / f"sub{suffix}")
    return sio.Subject(input=sio.ScalarImage(tmp_path / "sub.nii.gz"))


def test_the_threshold_marks_the_bright_voxels():
    raw = image_subject()
    out = sio.Compose([sio.ForegroundMaskExtractor()])(raw)
    assert isinstance(out["foreground_mask"], sio.LabelMap)
    assert torch.equal(out["foreground_mask"].data, (raw["input"].data > 0).float())


@pytest.mark.parametrize("suffix", ["_brain_mask.nii.gz", "_brainmask.nii", "_mask.nii.gz"])
@pytest.mark.parametrize("wrap", [lambda t: t, lambda t: sio.Compose([t])])
def test_a_file_beside_the_image_comes_first(tmp_path, suffix, wrap):
    stage = wrap(sio.ForegroundMaskExtractor(allow_lazy=False))
    mask = stage(_on_disk(tmp_path, suffix))["foreground_mask"].data
    assert mask[:, 3:9].all() and mask.sum() == mask[:, 3:9].numel()


def test_no_file_without_the_fallback_is_refused(tmp_path):
    stage = sio.ForegroundMaskExtractor(allow_lazy=False)
    for subject in (_on_disk(tmp_path), image_subject()):
        with pytest.raises(ValueError, match="no sidecar mask"):
            stage(subject)


def test_a_mask_already_there_stays():
    raw = image_subject()
    raw["foreground_mask"] = sio.LabelMap(tensor=torch.ones(raw["input"].shape))
    assert sio.ForegroundMaskExtractor()(raw)["foreground_mask"].data.all()
