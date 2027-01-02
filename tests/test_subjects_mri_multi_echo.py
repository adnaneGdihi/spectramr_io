"""``BundleMultiEcho``: sibling NIfTI files stacked as the channels of ``input``."""

from __future__ import annotations

import struct

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import image

SHAPE = (5, 4, 3)


def _echo(folder, k, dtype=np.float32, shape=SHAPE):
    x = (np.random.default_rng(k).random(shape) * 100).astype(dtype)
    path = folder / f"sub-01_echo-{k}.nii"
    sio.write_nifti(str(path), x, affine=np.diag([1.0, 1.5, 2.0, 1.0]))
    return str(path), x


def _subject(paths, **fields):
    return sio.Subject(input=image((1, *SHAPE)), sibling_echo_paths=paths, **fields)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
@pytest.mark.parametrize("compute", [torch.float32, torch.float64])
@pytest.mark.parametrize("chained", [False, True])
def test_the_echoes_are_the_channels_in_the_order_given(tmp_path, dtype, compute, chained):
    paths, arrays = zip(*(_echo(tmp_path, k, dtype) for k in (2, 1)), strict=True)
    t = sio.BundleMultiEcho(compute=compute)
    subject = _subject(list(paths), acquisition_metadata={"TE": [5.0, 10.0]})
    out = (sio.Compose([t]) if chained else t)(subject)
    assert out["input"].data.dtype == compute and out["n_echoes"] == 2
    assert np.array_equal(out["input"].data.numpy(), np.stack(arrays))


def test_without_siblings_the_input_is_counted():
    out = sio.BundleMultiEcho()(_subject(None))
    assert out["n_echoes"] == 1 and out["input"].shape == (1, *SHAPE)


def test_a_complex_echo_is_two_channels(tmp_path):
    paths = [_echo(tmp_path, k)[0] for k in range(4)]
    given = {"acquisition_metadata": {"TE": [5.0, 10.0]}}
    assert sio.BundleMultiEcho(complex_channels=True)(_subject(paths, **given))["n_echoes"] == 2
    with pytest.raises(ValueError, match="TE"):
        sio.BundleMultiEcho()(_subject(paths, **given))
    assert sio.BundleMultiEcho(validate_metadata=False)(_subject(paths, **given))["n_echoes"] == 4


def test_a_scaled_echo_is_read_in_float32_only(tmp_path):
    path, x = _echo(tmp_path, 1, np.int16)
    with open(path, "r+b") as f:  # scl_slope and scl_inter of the header
        f.seek(112)
        f.write(struct.pack("<2f", 2.0, 1.0))
    out = sio.BundleMultiEcho()(_subject([path]))
    assert np.array_equal(out["input"].data[0].numpy(), x.astype(np.float32) * 2 + 1)
    with pytest.raises(ValueError, match="float64 compute of a scaled echo is not served"):
        sio.BundleMultiEcho(compute=torch.float64)(_subject([path]))


def test_echoes_of_two_shapes_are_refused(tmp_path):
    paths = [_echo(tmp_path, 1)[0], _echo(tmp_path, 2, shape=(5, 4, 2))[0]]
    with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
        sio.BundleMultiEcho()(_subject(paths))


def test_a_missing_file_and_another_dtype_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="gone"):
        sio.BundleMultiEcho()(_subject([str(tmp_path / "gone.nii")]))
    with pytest.raises(ValueError, match="float32 or float64"):
        sio.BundleMultiEcho(compute=torch.float16)
