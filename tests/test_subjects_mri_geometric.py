"""``EnsureSpatialConsistency`` and ``SmartGeometricStandardization``."""

from __future__ import annotations

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import AFFINE, image, pair


@pytest.mark.parametrize("affine", [None, AFFINE], ids=["identity", "given"])
def test_every_image_gets_the_one_affine_and_keeps_its_voxels(affine):
    s = sio.Subject(a=image(affine=2 * AFFINE), b=image(kind=sio.LabelMap))
    out = sio.EnsureSpatialConsistency(affine)(s)
    for key in ("a", "b"):
        assert np.array_equal(out[key].affine, np.eye(4) if affine is None else affine)
        assert torch.equal(out[key].data, s[key].data) and type(out[key]) is type(s[key])
    assert np.array_equal(s["a"].affine, 2 * AFFINE)


def test_a_square_image_is_resized_and_another_is_padded_and_cropped():
    x = image((1, 6, 10, 2))
    out = sio.SmartGeometricStandardization((12, 12))(sio.Subject(input=image(), target=x, other=x))
    assert out["input"].shape == (1, 12, 12, 6) and out["target"].shape == (1, 12, 12, 2)
    assert torch.equal(out["target"].data[:, 3:9, 1:11], x.data)
    assert not out["target"].data[:, [0, 1, 2, 9, 10, 11]].any()
    assert torch.equal(out["other"].data, x.data)  # not one of the names it standardises


def test_a_label_map_keeps_its_values():
    s = sio.Subject(mri=sio.LabelMap(tensor=(image().data * 4).round()))
    out = sio.SmartGeometricStandardization((12, 12))(s)
    assert out["mri"].shape == (1, 12, 12, 6)
    assert set(out["mri"].data.unique().tolist()) <= set(s["mri"].data.unique().tolist())


def test_a_fractional_target_is_refused():
    with pytest.raises(TypeError, match="integer"):
        sio.SmartGeometricStandardization((8.5, 8))(pair())
