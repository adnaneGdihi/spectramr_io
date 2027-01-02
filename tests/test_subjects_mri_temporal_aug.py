"""The cine augmentations on the frame (channel) axis: draws, stamps and refusals."""

from __future__ import annotations

import pytest
from _mri_simple import (
    GPU,
    assert_deterministic,
    assert_device_matches,
    drawn,
    sio,
    subject,
    torch,
)

CINE = (8, 5, 4, 1)
STAGES = {
    "PhaseShiftTransform": {"max_shift": 3},
    "TemporalFlipTransform": {"p": 0.5},
    "FrameDropoutTransform": {"dropout_rate": 0.5},
}


@pytest.mark.parametrize("name", STAGES)
def test_draws_follow_the_scope(name):
    assert_deterministic(getattr(sio, name)(**STAGES[name]), shape=CINE)


def test_the_frames_move_as_the_stamp_says():
    x = subject(CINE)["input"].data
    out = drawn(sio.PhaseShiftTransform(3, include_zero=False), subject(CINE))
    shift = out["phase_shift_applied"]
    assert shift != 0 and torch.equal(out["input"].data, x.roll(shift, 0))
    assert torch.equal(out["target"].data, (2 * x).roll(shift, 0))
    flipped = drawn(sio.TemporalFlipTransform(p=1.0), subject(CINE))
    assert torch.equal(flipped["input"].data, x.flip(0))
    dropped = drawn(sio.FrameDropoutTransform(1.0), subject(CINE))
    assert int(dropped["input"].data.flatten(1).any(1).sum()) == 1
    assert torch.equal(dropped["target"].data, 2 * x)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: sio.PhaseShiftTransform(-1), "max_shift must be >= 0"),
        (lambda: sio.TemporalFlipTransform(1.5), r"p must be in \[0, 1\]"),
        (lambda: sio.FrameDropoutTransform(-0.1), r"dropout_rate must be in \[0, 1\]"),
    ],
)
def test_refusals(make, message):
    with pytest.raises(ValueError, match=message):
        make()


@GPU
@pytest.mark.parametrize("name", STAGES)
def test_the_device_moves_the_frames_the_host_moves(name):
    assert_device_matches(getattr(sio, name)(**STAGES[name]), subject(CINE))
