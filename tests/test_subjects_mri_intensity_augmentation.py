"""Brightness, contrast, Rician noise and motion blur: draws, refusals and the device's values."""

from __future__ import annotations

import copy
import pickle

import pytest
from _mri_simple import (
    GPU,
    assert_deterministic,
    assert_device_matches,
    assert_refused_on_device,
    drawn,
    sio,
    subject,
    torch,
)

#: Each stage with the device's tolerance; None: no device plan.
STAGES = {
    "RandomBrightness": (((0.5, 1.5),), 0.0),
    "RandomContrast": (((0.5, 1.5),), 1e-6),
    "RandomRicianNoise": ((0.1,), 1e-6),
    "RandomMotionBlur": ((0.8, 3), None),
}


@pytest.mark.parametrize("name", STAGES)
def test_draws_follow_the_scope_and_exclude_is_honoured(name):
    make, args = getattr(sio, name), STAGES[name][0]
    out = assert_deterministic(make(*args))
    assert [n for n, _ in out.applied_transforms] == [name]
    kept = drawn(make(*args, exclude=("target",)), subject())
    assert torch.equal(kept["target"].data, subject()["target"].data)
    assert torch.equal(drawn(make(*args, p=0.0), subject())["input"].data, subject()["input"].data)


def test_the_values_are_those_of_the_draw():
    x = subject()["input"].data
    ratio = drawn(sio.RandomBrightness((2.0, 3.0)), subject())["input"].data / x
    assert float(ratio.min()) >= 2.0 and float(ratio.max()) <= 3.0
    assert float(ratio.max() - ratio.min()) < 1e-5
    got = drawn(sio.RandomContrast((0.5, 0.5)), subject())["input"].data
    assert torch.allclose(got, (x - x.mean()) * 0.5 + x.mean(), atol=1e-6)
    # Of a zero image the noise is Rayleigh: its mean square is 2 sigma^2.
    empty = sio.Subject(input=sio.ScalarImage(tensor=torch.zeros(1, 32, 32, 32)))
    noise = drawn(sio.RandomRicianNoise(0.5), empty)["input"].data
    assert float(noise.min()) >= 0 and abs(float(noise.square().mean()) - 0.5) < 0.02


def _blurred(transform, sample="s"):
    delta = torch.zeros(1, 5, 5, 5)
    delta[0, 2, 2, 2] = 1.0
    return drawn(transform, sio.Subject(input=sio.ScalarImage(tensor=delta)), sample)["input"].data


def test_motion_blur_keeps_one_direction_per_instance_and_a_pickle_keeps_it():
    a, b = sio.RandomMotionBlur(1.5), sio.RandomMotionBlur(1.5)
    want = _blurred(a)
    assert torch.equal(want, _blurred(a, "another sample"))
    assert not torch.equal(want, _blurred(b))
    assert int(b.instance_key) == int(a.instance_key) + 1
    for twin in (pickle.loads(pickle.dumps(a)), copy.deepcopy(a)):
        assert twin.instance_key == a.instance_key and torch.equal(want, _blurred(twin))
    assert int(sio.RandomMotionBlur(1.5).instance_key) == int(b.instance_key) + 1


def test_refusals():
    with pytest.raises(ValueError, match="at least blur_kernel_size=9"):
        drawn(sio.RandomMotionBlur(0.5, 9), subject())
    with pytest.raises(ValueError, match="needs blur_kernel_size >= 1"):
        drawn(sio.RandomMotionBlur(0.5, 0), subject())
    with pytest.raises(RuntimeError, match="mean"):
        drawn(sio.RandomContrast((0.5, 1.5)), subject(dtype=torch.int16))
    with pytest.raises(RuntimeError, match=r"spectramr_io\.(seed|draw_scope)"):
        sio.RandomBrightness((0.5, 1.5))(subject())


@GPU
@pytest.mark.parametrize("name", STAGES)
def test_the_device_computes_what_the_host_does_or_refuses(name):
    args, tol = STAGES[name]
    stage = getattr(sio, name)(*args)
    if tol is None:
        assert_refused_on_device(stage, subject())
    else:
        assert_device_matches(stage, subject(), tol)
