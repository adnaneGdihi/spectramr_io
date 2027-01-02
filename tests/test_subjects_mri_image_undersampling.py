"""``RetrospectiveImageUndersampling``: every mask type, fixed per shape."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import image, run
from spectramr_io.subjects.mri.image_undersampling import MASK_TYPES


@pytest.mark.parametrize("mask_type", MASK_TYPES)
def test_every_mask_type_undersamples_the_same_way_each_time(mask_type):
    stage = sio.RetrospectiveImageUndersampling(mask_type=mask_type)
    x = image((1, 32, 24, 1))
    first = run(stage, sio.Subject(input=x), seed=1)["input"].data
    assert torch.equal(first, run(stage, sio.Subject(input=x), seed=2)["input"].data)
    assert not torch.allclose(first, x.data.abs())


def test_only_the_named_image_changes():
    x, y = image(seed=1), image(seed=2)
    stage = sio.RetrospectiveImageUndersampling(image_key="a")
    out = stage(sio.Subject(a=x, target=y))
    assert torch.equal(out["target"].data, y.data) and not torch.equal(out["a"].data, x.data)
    same = sio.RetrospectiveImageUndersampling(acceleration=1.0)(sio.Subject(input=x))
    assert torch.equal(same["input"].data, x.data)


def test_refusals():
    for options in ({"acceleration": 0.5}, {"center_fraction": 0.0}, {"mask_type": "nope"}):
        with pytest.raises(ValueError, match=next(iter(options))):
            sio.RetrospectiveImageUndersampling(**options)
    with pytest.raises(KeyError, match="'input'"):
        sio.RetrospectiveImageUndersampling()(sio.Subject(other=image()))
