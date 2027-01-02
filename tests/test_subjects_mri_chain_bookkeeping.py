"""``_KSpaceToInputTransform`` from ``sio``."""

from __future__ import annotations

from _mri_physics import GPU, alone_and_in_compose, assert_device_matches, rand, sio, subject, torch

STAGE = sio._KSpaceToInputTransform()


def _subject():
    k = rand(4, 8, 6, 2)
    return subject(kspace=k, measured_kspace=k * 0.5)


def test_the_measurement_is_the_input():
    data = _subject()
    out = alone_and_in_compose(STAGE, _subject)
    assert torch.equal(out["input"].data, data["measured_kspace"].data)
    assert "input" not in data


def test_a_subject_without_kspace_is_left_as_it_is():
    data = subject(image=rand(1, 4, 4, 1))
    assert set(STAGE(data)) == set(data)


@GPU
def test_cuda():
    assert_device_matches(STAGE, _subject, 0.0, ("input",))
