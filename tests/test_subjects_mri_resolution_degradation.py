"""``ResolutionDegradation``: what it records, its keyed draw and its refusals."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import pair, scoped
from spectramr_io.subjects.mri.resolution_degradation import STAMP_KEY


def test_the_input_loses_resolution_and_the_target_does_not():
    s = pair()
    t = sio.ResolutionDegradation([0.5], [4.0], run_seed=1)
    out = scoped(t, s)
    assert out[STAMP_KEY] == "fraction=0.5;slice_thickness_mm=4.0"
    assert out["input"].shape == s["input"].shape
    assert not torch.equal(out["input"].data, s["input"].data)
    assert torch.equal(out["target"].data, s["target"].data)
    assert [name for name, _ in out.applied_transforms] == [
        "SliceProfileTransform", "ResolutionDegradation",
    ]  # fmt: skip


def test_the_draw_is_fixed_by_the_seed_and_varies_over_samples():
    t = sio.ResolutionDegradation([0.25, 0.5, 0.75, 1.0], run_seed=1)
    drawn = [scoped(t, pair(file_id=f"f{i}"))[STAMP_KEY] for i in range(12)]
    again = [scoped(t, pair(file_id=f"f{i}"))[STAMP_KEY] for i in range(12)]
    assert drawn == again and len(set(drawn)) > 1


def test_the_record_lists_the_declaration():
    assert sio.ResolutionDegradation([0.5], [3], run_seed=7).applied_record() == {
        "fractions": [0.5], "slice_thickness_mm_choices": [3.0], "profile": "sinc_gauss",
        "keys": ["input"], "run_seed": 7,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (([],), "fractions must be a non-empty list"),
        (([1.5],), "fractions must be a non-empty list"),
        (([0.5], [-1.0]), "slice_thickness_mm must be > 0"),
        (([0.5], [2.0], "box"), "profile must be one of"),
    ],
)
def test_a_bad_option_is_refused(args, message):
    with pytest.raises(ValueError, match=message):
        sio.ResolutionDegradation(*args)
