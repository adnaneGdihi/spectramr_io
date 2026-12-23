"""`image_domain_crop_or_pad` on the `universal_fastmri_h5` item against a torch reference of
spectraMR's `crop_or_pad_kspace_in_image_domain`: both size parities, crop and pad, the never
acquired lines, the voxel spacing of the resized plane, and the refusals."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_io")
plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

FAMILY = "universal_fastmri_h5"
OPTIONS = [
    ("head.CoilCombineTransform.method", "none"),
    ("head.CoilCombineTransform.pairing", "slice_interleave"),
    ("precision", "single"),
    ("compute", None),
]
HEADER = (
    '<?xml version="1.0"?><ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD"><encoding>'
    "<reconSpace><matrixSize><x>10</x><y>8</y><z>1</z></matrixSize>"
    "<fieldOfView_mm><x>20</x><y>24</y><z>5</z></fieldOfView_mm></reconSpace>"
    "</encoding></ismrmrdHeader>"
)


def _fit(x: torch.Tensor, axis: int, target: int) -> torch.Tensor:
    n = x.shape[axis]
    if n >= target:
        return x.narrow(axis, n // 2 - target // 2, target)
    shape = list(x.shape)
    shape[axis] = target
    out = x.new_zeros(shape)
    out.narrow(axis, target // 2 - n // 2, n).copy_(x)
    return out


def _support(k: torch.Tensor, axis: int, m: int) -> torch.Tensor:
    lines = k.abs().sum(dim=tuple(d for d in range(k.ndim) if d != axis)) > 0
    n = lines.numel()
    j = torch.arange(m, dtype=torch.float64)
    at = torch.round((j - m // 2) * n / m + n // 2).long()
    inside = (at >= 0) & (at < n)
    out = torch.zeros(m, dtype=torch.bool)
    out[inside] = lines[at[inside]]
    return lines if n == m else out


def reference(k: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`(C, H, W, D)` k-space resized through its image, by torch."""
    dims = (-2, -1)
    x = torch.fft.ifftshift(k.permute(0, 3, 1, 2), dim=dims)
    image = torch.fft.fftshift(torch.fft.ifft2(x, norm="ortho"), dim=dims)
    image = _fit(_fit(image, -2, size[0]), -1, size[1])
    y = torch.fft.fft2(torch.fft.ifftshift(image, dim=dims), norm="ortho")
    out = torch.fft.fftshift(y, dim=dims).permute(0, 2, 3, 1)
    acquired = _support(k, 1, size[0])[None, :, None, None]
    acquired = acquired & _support(k, 2, size[1])[None, None, :, None]
    return torch.where(acquired, out, torch.zeros_like(out))


def _write(path, k, header=True):
    with h5py.File(path, "w") as f:
        f["kspace"] = k
        if header:
            f["ismrmrd_header"] = HEADER
    return str(path)


def _item(path, size, slice_index=0, precision="single"):
    options = [("image_domain_crop_or_pad", list(size)), *OPTIONS] if size else list(OPTIONS)
    options = [(n, precision if n == "precision" else v) for n, v in options]
    idx = native.DatasetIndex(FAMILY, [(path, slice_index, "g", [], [])], options)
    return idx.get(0, plane.ScalarImage, plane.Subject, None)


def _kspace(shape, dtype):
    g = np.random.default_rng(7)
    k = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(dtype)
    k[..., :3] = 0  # never-acquired columns, and two rows
    k[..., 1:3, :] = 0
    return k


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(2, 3, 16, 12), (2, 3, 15, 13), (2, 3, 6, 7)])
@pytest.mark.parametrize("size", [(8, 10), (9, 9), (16, 12), (20, 17)])
def test_matches_the_torch_reference(tmp_path, dtype, shape, size):
    path = _write(tmp_path / "v.h5", _kspace(shape, dtype))
    precision = "double" if dtype is np.complex128 else "single"
    whole = _item(path, None, 1, precision)["kspace"].data
    got = _item(path, size, 1, precision)
    want = reference(whole, size)
    k = got["kspace"].data
    assert k.shape == want.shape and k.dtype == want.dtype
    err = float((k - want).abs().max() / want.abs().max())
    assert err <= 1e-6, err
    assert torch.equal(k == 0, want == 0)
    assert got["input"] is got["kspace"]
    assert torch.equal(got["target"].data, k)


def test_a_volume_record_crops_every_slice(tmp_path):
    path = _write(tmp_path / "v.h5", _kspace((3, 2, 16, 12), np.complex64))
    whole = _item(path, None, None)["kspace"].data
    got = _item(path, (8, 8), None)["kspace"].data
    assert got.shape == (2, 8, 8, 3)
    want = reference(whole, (8, 8))
    assert float((got - want).abs().max() / want.abs().max()) <= 1e-6


def test_the_voxel_spacing_is_that_of_the_resized_plane(tmp_path):
    path = _write(tmp_path / "v.h5", _kspace((1, 1, 16, 12), np.complex64))
    assert "voxel_spacing_mm" not in _item(path, None)
    got = _item(path, (8, 10))["voxel_spacing_mm"]
    assert got.tolist() == [3.0, 2.0]


def test_refusals(tmp_path):
    path = _write(tmp_path / "v.h5", _kspace((1, 1, 8, 8), np.complex64))
    for bad in ((4,), (0, 4)):
        with pytest.raises(ValueError, match="image_domain_crop_or_pad"):
            _item(path, bad)
    with h5py.File(tmp_path / "img.h5", "w") as f:
        f["reconstruction_rss"] = np.ones((1, 8, 8), np.float32)
    with pytest.raises(ValueError, match="served an image"):
        _item(str(tmp_path / "img.h5"), (4, 4))
