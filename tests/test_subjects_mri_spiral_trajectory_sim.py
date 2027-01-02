"""``MRFSpiralTrajectorySimulation``: the window of interleaves each schedule gives."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

import math

from _sampling_stages import image
from spectramr_io.subjects.mri.spiral_rotation import ROTATION_SCHEDULES, rotation_angles

GOOD = {"schedule": "linear", "n_timepoints": 20, "seed": 3, "frames_per_input": 6}


def test_the_schedules():
    golden = rotation_angles("golden_angle", 3, 48, 0)
    assert golden.tolist() == pytest.approx([0.0, 2.39996323, 4.79992646])
    assert rotation_angles("linear", 5, 4, 0).tolist() == pytest.approx(
        [0.0, math.pi / 2, math.pi, 3 * math.pi / 2, 0.0]
    )
    random = rotation_angles("random", 100, 48, 7)
    assert torch.equal(random, rotation_angles("random", 100, 48, 7))
    assert not torch.equal(random, rotation_angles("random", 100, 48, 8))
    with pytest.raises(ValueError, match="Unknown spiral rotation schedule"):
        rotation_angles("spin", 5, 4, 0)


@pytest.mark.parametrize("schedule", ROTATION_SCHEDULES)
def test_the_image_before_is_kept_as_the_target(schedule):
    x = image((1, 16, 16, 1)).data.abs()
    stage = sio.MRFSpiralTrajectorySimulation(**{**GOOD, "schedule": schedule})
    out = stage(sio.Subject(input=sio.ScalarImage(tensor=x)))
    assert torch.equal(out["target"].data, x) and not torch.allclose(out["input"].data, x)


def test_the_record_gives_the_window():
    record = sio.MRFSpiralTrajectorySimulation(**GOOD).applied_record()
    assert (record["window"], record["nominal_acceleration"]) == ([0, 6], 8.0)
    assert record["first_angles_deg"] == [0.0, 7.5, 15.0, 22.5, 30.0, 37.5]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("schedule", "spin"),
        ("n_timepoints", 0),
        ("seed", None),
        ("frames_per_input", 21),
        ("dcf_iterations", 0),
    ],
)
def test_a_bad_option_is_refused(option, value):
    with pytest.raises(ValueError, match=option):
        sio.MRFSpiralTrajectorySimulation(**{**GOOD, option: value})
