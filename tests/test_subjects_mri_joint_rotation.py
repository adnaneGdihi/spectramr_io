"""``JointKSpaceImageRotation``: one element per sample for every image, and its refusals."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import image, pair, scoped


def test_the_images_of_a_sample_turn_together():
    s = sio.Subject(input=image(), target=image(), file_id="f")
    out = scoped(sio.JointKSpaceImageRotation(run_seed=1), s)
    assert torch.equal(out["input"].data, out["target"].data)
    assert not torch.equal(out["input"].data, s["input"].data)


def test_the_element_is_fixed_by_the_seed_and_the_sample():
    def turned(seed, file_id="f"):
        t = sio.JointKSpaceImageRotation(group="SE2", run_seed=seed)
        return scoped(t, pair(file_id=file_id))["input"].data

    assert torch.equal(turned(1), turned(1))
    assert not torch.equal(turned(1), turned(2)) and not torch.equal(turned(1), turned(1, "g"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"group": "SO3"}, "Unsupported group 'SO3'"),
        ({"angle_distribution": "normal"}, "Unsupported angle_distribution 'normal'"),
    ],
)
def test_an_unknown_option_value_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        sio.JointKSpaceImageRotation(**options)


def test_a_half_precision_image_is_refused_by_name():
    s = sio.Subject(input=image(dtype=torch.float16), file_id="f")
    with pytest.raises(TypeError, match="half-precision grid"):
        scoped(sio.JointKSpaceImageRotation(run_seed=1), s)


def test_a_draw_needs_a_scope():
    with pytest.raises(RuntimeError, match="draw_scope"):
        sio.JointKSpaceImageRotation(run_seed=1)(pair())
