"""``_ResampleToReferenceTransform`` with a plain rule: which image leads and which ones move."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import image


def by_shape(reference, name, grids):
    return "keep" if grids[reference][0] == grids[name][0] else "resample"


def _subject(**shapes):
    return sio.Subject({name: image((1, *shape)) for name, shape in shapes.items()})


@pytest.mark.parametrize("chained", [False, True])
def test_only_the_image_on_another_grid_is_resampled(chained):
    s = _subject(a=(8, 8, 6), input=(8, 8, 6), coarse=(6, 8, 5))
    t = sio._ResampleToReferenceTransform(by_shape)
    out = (sio.Compose([t]) if chained else t)(s)
    want = sio.Resample(target=s["input"], include=["coarse"])(s)["coarse"].data
    assert out["coarse"].shape == (1, 8, 8, 6) and torch.equal(out["coarse"].data, want)
    assert torch.equal(out["a"].data, s["a"].data) and s["coarse"].shape == (1, 6, 8, 5)


@pytest.mark.parametrize(
    ("names", "reference"),
    [("kspace input image", "image"), ("kspace input", "input"), ("a kspace", "kspace"), ("b a", "b")],
)
def test_the_reference_is_the_first_known_name_or_the_first_image(names, reference):
    grids = dict.fromkeys(names.split(), ((4, 4, 2), None))
    assert sio._ResampleToReferenceTransform(by_shape)._steps(grids)[0] == reference


def test_one_image_is_left_alone():
    def never(*_):
        raise AssertionError

    t, s = sio._ResampleToReferenceTransform(never), _subject(input=(8, 8, 6))
    assert torch.equal(t(s)["input"].data, s["input"].data)
    assert t._plane_keeps({"input": ((1, 8, 8, 6), None)})


def test_a_refusal_of_the_rule_reaches_the_caller_and_an_unknown_step_is_refused():
    def refuses(reference, name, grids):
        raise ValueError(f"{name} does not cover {reference}")

    s = _subject(input=(8, 8, 6), target=(8, 8, 6))
    with pytest.raises(ValueError, match="target does not cover input"):
        sio._ResampleToReferenceTransform(refuses)(s)
    with pytest.raises(ValueError, match="keep or resample"):
        sio._ResampleToReferenceTransform(lambda *_: "move")(s)
