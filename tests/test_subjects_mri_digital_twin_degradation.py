"""``DigitalTwinDegradation`` from ``sio``."""

from __future__ import annotations

import pytest
from _mri_physics import (
    GPU,
    alone_and_in_compose,
    assert_device_matches,
    drawn,
    rand,
    sio,
    subject,
    torch,
)

PLAN = [("motion", 0.5), ("b0", 0.3), ("noise", 0.4)]
LEVELS = {"max_translation_mm": 5.0, "snr_min": 5.0}


def _stage(plan=PLAN, levels=LEVELS, **options):
    return sio.DigitalTwinDegradation(plan, levels, **{"pe_axis": "W", "run_seed": 7, **options})


def _subject(voxel=(0.9, 1.1), **entries):
    if voxel is not None:
        entries["voxel_spacing_mm"] = torch.tensor(voxel)
    return subject(kspace=rand(8, 16, 12, 2), **entries)


def test_the_kspace_is_corrupted_and_the_clean_one_is_the_target():
    stage = _stage()
    out = alone_and_in_compose(stage, _subject)
    assert torch.equal(out["target"].data, _subject()["kspace"].data)
    assert not torch.equal(out["input"].data, out["target"].data)
    for other in (
        drawn(stage, _subject(slice_index=3)),
        drawn(_stage(run_seed=8), _subject()),
    ):
        assert not torch.equal(other["input"].data, out["input"].data)


def test_motion_is_converted_with_the_voxel_size():
    stamped = drawn(_stage(), _subject())["input"].data
    level = drawn(_stage(levels={**LEVELS, "motion_voxel_mm": 1.0}), _subject(None))["input"].data
    torch.testing.assert_close(stamped, level)
    assert not torch.allclose(drawn(_stage(), _subject((0.4, 0.4)))["input"].data, stamped)
    with pytest.raises(ValueError, match="voxel size is unknown"):
        drawn(_stage(), _subject(None))
    drawn(_stage([("noise", 0.4)]), _subject(None))


class _Declared(sio.DigitalTwinDegradation):
    """A subclass with a voxel size of its own."""

    def _motion_voxel_mm(self, subject):
        return 2.0


def _declared():
    return _Declared(PLAN, LEVELS, pe_axis="W", run_seed=7)


def test_a_subclass_may_say_the_voxel_size():
    level = _stage(levels={**LEVELS, "motion_voxel_mm": 2.0})
    for voxel in (None, (0.9, 1.1)):
        got, want = (drawn(s, _subject(voxel))["input"].data for s in (_declared(), level))
        assert torch.equal(got, want)


@pytest.mark.parametrize("plan", [[("warp", 0.5), ("noise", 0.1)], [("b0", 0.5)]])
def test_a_plan_is_refused(plan):
    with pytest.raises(ValueError):
        drawn(_stage(plan), _subject())


def test_the_axis_is_required_and_recorded():
    with pytest.raises(ValueError, match="pe_axis must be one of"):
        _stage(pe_axis="D")
    assert _stage().applied_record() == {
        "pe_axis": "W", "snr_convention": "power_db", "seed_stream": "data_sample", "run_seed": 7,
    }  # fmt: skip


@GPU
def test_cuda_matches_the_host():
    assert_device_matches(_stage(), _subject, 5e-5, ["input", "target", "kspace"])
    assert_device_matches(_declared(), _subject, 5e-5, ["input", "target", "kspace"])
