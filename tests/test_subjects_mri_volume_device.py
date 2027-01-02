"""Every volume stage on a CUDA device against the same call on the CPU."""

from __future__ import annotations

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _volume_samples import OPTIONS, linked, stage, subject, write_template
from spectramr_io import gpu

pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
NAMES = sorted(OPTIONS)
#: The stages without an iterative fit; the others may stop elsewhere on another device.
DIRECT = {"CanonicalOrientation", "GibbsUnringing", "SliceTimingCorrection", "SpatialSmoothing"}


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> str:
    return write_template(tmp_path_factory.mktemp("template") / "t1.nii")


def _close(name, key, got, want):
    assert got.shape == want.shape and got.dtype == want.dtype, key
    off = float((got.cpu().double() - want.double()).abs().mean())
    size = float(want.double().abs().mean())
    print(f"PARITY {name} {key} mean|d|/mean|x| = {off / max(size, 1e-12):.3g}")
    assert off <= (1e-5 if name in DIRECT else 0.02) * size + 1e-3 * (name not in DIRECT), key


@pytest.mark.parametrize("name", NAMES)
def test_a_subject_on_the_device_gives_the_host_result(name, template):
    step, given = stage(name, template), subject(name)
    want, got = step(given), step(given.to("cuda"))
    assert {*got} == {*want}
    for key, value in want.items():
        if hasattr(value, "affine"):
            assert got[key].data.is_cuda
            _close(name, key, got[key].data, value.data)
            assert type(got[key]) is type(value)
            np.testing.assert_allclose(got[key].affine, value.affine)
        elif torch.is_tensor(value) and value.is_floating_point():
            _close(name, key, got[key], value)


@pytest.mark.parametrize("name", NAMES)
def test_a_loader_on_the_device_gives_the_host_batch(name, template):
    """Between native stages that draw, so the counters are carried over the torch step."""
    first = [] if name == "CanonicalOrientation" else [sio.RandomFlip(axes=(0,))]
    chain = sio.Compose([*first, stage(name, template), sio.RandomNoise(std=(0.001, 0.002))])
    data = [subject(name), subject(name, 1)]
    sio.seed(7)
    try:
        want, got = (
            next(
                iter(
                    sio.SubjectsLoader(
                        sio.SubjectsDataset(data, chain), batch_size=2, device=device
                    )
                )
            )
            for device in (None, "cuda")
        )
    finally:
        sio.seed(None)
    assert {*got} == {*want}
    for key in ("input", "target"):
        assert got[key]["data"].is_cuda
        _close(name, key, got[key]["data"], want[key]["data"])
        np.testing.assert_allclose(got[key]["affine"], want[key]["affine"])


def test_every_name_of_a_defaced_image_is_cleared_and_a_changed_one_is_refused():
    data = sio.SubjectsDataset([linked(), linked()], transform=sio.Deface())
    [batch] = sio.SubjectsLoader(data, batch_size=2, device="cuda")
    for out in (sio.Deface()(linked().to("cuda")), batch):
        x = {k: out[k]["data"] for k in ("image", "kspace", "input", "target")}
        gone = x.pop("target") == 0
        assert float(gone.float().mean()) > 0.05
        for name, data in x.items():
            assert float(data[gone].abs().max()) == 0, name
    with pytest.raises(ValueError, match="would keep the face"):
        sio.Compose([sio.ZNormalization(), sio.Deface()])(linked().to("cuda"))


def test_scans_of_unlike_orientation_end_in_one_batch():
    data = [subject("CanonicalOrientation"), subject()]
    data[0]["input"] = sio.ScalarImage(
        tensor=data[0]["input"].data.transpose(2, 3), affine=data[1]["input"].affine
    )
    data[0]["target"] = data[0]["input"]
    chain = sio.Compose([sio.CanonicalOrientation(), sio.CropOrPad((24, 24, 24))])
    want, got = (
        next(
            iter(sio.SubjectsLoader(sio.SubjectsDataset(data, chain), batch_size=2, device=device))
        )
        for device in (None, "cuda")
    )
    assert torch.equal(got["input"]["data"].cpu(), want["input"]["data"])
