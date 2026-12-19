"""The plane ``Pad`` stage fills uint16 data with its maximum/minimum as ``transform:pad`` does: one
owner of the statistic fill (``kernels/math/fill.rs``), ordered as unsigned 16-bit values."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from spectramr_io import dispatch

BOUNDS = (1, 0, 0, 1, 0, 0)
WIDTHS = ((0, 0), (1, 0), (0, 1), (0, 0))


def _stage(x, mode):
    s = T.Subject(image=T.ScalarImage(tensor=x.clone()))
    return T.Pad(BOUNDS, padding_mode=mode)(s)["image"].data


@pytest.mark.parametrize(("mode", "fill"), [("maximum", 23), ("minimum", 0)])
def test_uint16_statistic_pad_fills_like_transform_pad(mode, fill):
    x = torch.from_numpy(np.arange(24, dtype=np.uint16).reshape(1, 2, 3, 4))
    got = _stage(x, mode)
    want = dispatch.op("transform:pad", x, widths=WIDTHS, mode=mode)
    assert got.dtype == want.dtype == torch.uint16
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert got[0, 0, 0, 0].item() == fill


@pytest.mark.parametrize(("mode", "fill"), [("maximum", 65535), ("minimum", 1)])
def test_uint16_extremes_order_as_unsigned_values(mode, fill):
    # 65535 is -1 as int16: a signed ordering would pick it as the minimum.
    v = np.array([7, 65535, 1, 40000, 32768, 9], dtype=np.uint16).reshape(1, 1, 2, 3)
    got = _stage(torch.from_numpy(v), mode)
    assert int(got.view(torch.int16)[0, 0, 0, 0].item()) & 0xFFFF == fill
