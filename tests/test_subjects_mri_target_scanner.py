"""``TargetScanner`` from ``sio``."""

from __future__ import annotations

import numpy as np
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

ARGS = {
    "protocol": "hyperfine_rc8_axial", "tissue_contrast": "keep", "slice_mm": 5.0,
    "source_contrasts": ("T1",), "run_seed": 11,
}  # fmt: skip
SIZES = [(0.9375, 0.9375), (0.8, 0.9375), (0.9375, 0.9375)]


def _step(**changed):
    return sio.TargetScanner(**{**ARGS, **changed})


def _subject(seed=0, spacing=SIZES[0], affine=None, **stamps):
    x = rand(1, 64, 80, 2, seed=seed).abs()
    images = {k: sio.ScalarImage(tensor=x, affine=affine) for k in ("input", "target")}
    if spacing is not None:
        stamps["voxel_spacing_mm"] = torch.tensor(spacing)
    return subject(**images, **{"file_id": f"f{seed}", **stamps})


def _batch(device="cpu"):
    items = [_subject(i, s) for i, s in enumerate(SIZES)]
    images = {
        k: {
            "data": torch.stack([s[k].data for s in items]).to(device),
            "affine": torch.eye(4, dtype=torch.float64).expand(3, 4, 4),
        }
        for k in ("input", "target")
    }
    stamps = {"file_id": [s["file_id"] for s in items], "slice_index": torch.tensor([2, 2, 2])}
    # A chain drops the stamp from the batch it hands on; the source batch still has it.
    stamps["voxel_spacing_mm"] = None
    return items, {**images, **stamps}, {"voxel_spacing_mm": torch.tensor(SIZES)}


@pytest.mark.parametrize("protocol", ["hyperfine_rc8_axial", "osi2one_47mt_tse"])
def test_the_input_is_converted_and_the_target_is_not(protocol):
    out = alone_and_in_compose(_step(protocol=protocol), _subject)
    before = _subject()["target"].data
    assert torch.equal(out["target"].data, before)
    assert out["input"].data.shape == before.shape and out["input"].data.dtype == before.dtype
    assert not torch.allclose(out["input"].data, before, atol=0.05)


def test_the_noise_follows_the_seed_the_file_and_the_slice():
    first = _step()(_subject())["input"].data
    for other in (
        _step()(_subject(slice_index=4)),
        _step()(_subject(file_id="other")),
        _step(run_seed=12)(_subject()),
    ):
        assert not torch.equal(first, other["input"].data)
    with pytest.raises(RuntimeError, match="run_seed"):
        _step(run_seed=None)(_subject())


def test_the_batched_form_is_the_items_form():
    items, batch, source = _batch()
    out = _step().apply_device_batch(batch, source)
    alone = torch.stack([_step()(s)["input"].data for s in items])
    torch.testing.assert_close(out["input"]["data"], alone, rtol=0, atol=1e-6)


def test_the_voxel_size_has_exactly_one_source():
    scaled = np.diag([0.9375, 0.9375, 5.0, 1.0])
    by_stamp = _step()(_subject())["input"].data
    declared = _step(voxel_spacing_mm=SIZES[0])
    assert torch.equal(_step()(_subject(spacing=None, affine=scaled))["input"].data, by_stamp)
    assert torch.equal(declared(_subject(spacing=None))["input"].data, by_stamp)
    for step, data in (
        (_step(), _subject(spacing=None)),
        (_step(), _subject(affine=scaled)),
        (declared, _subject()),
    ):
        with pytest.raises(ValueError, match="must have one source"):
            step(data)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"protocol": "swoop"}, "unknown low-field protocol"),
        ({"tissue_contrast": "convert"}, "needs T1w, T2w and labels"),
        ({"source_contrasts": ("T1", "T2")}, "one contrast of"),
        ({"source_contrasts": ("FLAIR",)}, "one contrast of"),
        ({"slice_mm": 1.0}, "slices are not resampled"),
        ({"apodization": 1.5}, "apodization"),
        ({"noise_scale": float("nan")}, "noise_scale"),
        ({"voxel_spacing_mm": (1.0,)}, "voxel_spacing_mm"),
    ],
)
def test_an_option_is_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        _step(**changed)


def test_a_complex_image_is_refused_and_the_record_says_simulated():
    data = _subject()
    data["target"].set_data(data["target"].data.to(torch.complex64))
    with pytest.raises(ValueError, match="one real channel"):
        _step()(data)
    record = _step().applied_record()
    assert record["status"] == "SIMULATED" and record["field_t"] == 0.064


@GPU
def test_cuda_gives_what_the_host_does():
    _, host, source = _batch()
    want = _step().apply_device_batch(host, source)["input"]["data"]
    got = _step().apply_device_batch(_batch("cuda")[1], source)["input"]["data"]
    assert got.is_cuda
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=1e-4 * float(want.max()))
    assert_device_matches(_step(), _subject, 1e-4, ("input", "target"))
