"""The CUDA `Affine` with the Otsu border default: bitwise the host stage, and the host's refusals
(non-finite or constant borders) reported through the item's status."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
SHAPES = [(2, 1, 40, 36, 12), (2, 2, 33, 17, 9), (1, 1, 64, 48, 1), (1, 1, 96, 80, 40)]
KW = dict(scales=(0.9, 1.1, 1.0), degrees=(8, 0, -4), translation=(0, 1, 0),
          default_pad_value="otsu")  # fmt: skip


def _vol(shape, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    v = torch.rand(shape, generator=g, dtype=torch.float32) * 4 - 1  # zeros and negatives below
    v[..., ::7, :, :] = 0.0
    return v


def _host(stage, v):
    out = []
    for k in range(v.shape[0]):
        s = T.Subject(input=T.ScalarImage(tensor=v[k].clone()), file_id=f"p{k}", slice_index=0)
        with T.draw_scope(f"p{k}", pass_index=0, seed=13):
            out.append(stage(s)["input"].data.numpy())
    return np.stack(out)


def _affine(**kw):
    from spectramr.data.plane.affine import Affine

    return Affine(**{**KW, **kw})


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("interp", ["linear", "nearest"])
def test_affine_otsu_is_bitwise_the_host(shape, interp) -> None:
    st = _affine(image_interpolation=interp)
    v = _vol(shape)
    v.view(-1)[0] = float("nan")  # a NaN border voxel: histogram bin 0, and every mean NaN
    v[-1, 0, 0, 0, -1] = 0.5
    host = _host(st, v)
    dev = gpu.transform("Affine", v.cuda(), st._plane_options()).cpu().numpy()
    gpu.check()
    print(f"otsu {shape}: {int((dev.view(np.uint32) != host.view(np.uint32)).sum())} differ")
    np.testing.assert_array_equal(dev.view(np.uint32), host.view(np.uint32))


@GPU
def test_affine_otsu_with_no_nonzero_value_below_takes_the_mean_of_all() -> None:
    st = _affine()
    v = torch.zeros((1, 1, 20, 18, 7))
    v[..., 0, :, :] = 3.0  # one face high, the rest zero: below the threshold only zeros
    v[..., 5:15, 5:13, 2:5] = torch.rand((10, 8, 3))
    host = _host(st, v)
    dev = gpu.transform("Affine", v.cuda(), st._plane_options()).cpu().numpy()
    gpu.check()
    np.testing.assert_array_equal(dev.view(np.uint32), host.view(np.uint32))


@GPU
@pytest.mark.parametrize("plant,match", [
    ("constant", "histogram of the borders is empty"),
    ("inf", "non-finite values"),
])  # fmt: skip
def test_affine_otsu_reports_the_hosts_refusal(plant, match) -> None:
    st = _affine()
    v = _vol((2, 1, 12, 10, 6))
    bad = torch.zeros((12, 10, 6))
    bad[3:9, 3:7, 2:4] = 1.0
    if plant == "inf":
        bad[0, 0, 0] = float("inf")
    v[1, 0] = bad
    with pytest.raises(ValueError, match=match):
        _host(st, v[1:])
    gpu.transform("Affine", v.cuda(), st._plane_options())
    with pytest.raises(ValueError, match=match):
        gpu.check()


@GPU
def test_affine_otsu_never_syncs_the_host() -> None:
    st = _affine()
    x = _vol((2, 2, 33, 17, 9)).cuda()
    first = gpu.transform("Affine", x, st._plane_options())
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = gpu.transform("Affine", x, st._plane_options())
    finally:
        torch.cuda.set_sync_debug_mode("default")
    gpu.check()
    assert torch.equal(first.view(torch.int32), again.view(torch.int32))
