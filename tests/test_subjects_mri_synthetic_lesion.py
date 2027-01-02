"""``SyntheticLesionTransform`` from ``sio``."""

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


def _subject(**entries):
    image = rand(1, 16, 12, 8).abs()
    return subject(input=image, target=image * 2, **entries)


@pytest.mark.parametrize("kind", ["wmh", "edema", {"d_rho": 0.1, "d_t1": 100.0, "d_t2": 50.0}])
def test_lesions_follow_the_seed_and_the_sample(kind):
    stage = sio.SyntheticLesionTransform(kind, n_lesions=2, run_seed=7)
    out = alone_and_in_compose(stage, _subject)
    assert out["input"].data.shape == (1, 16, 12, 8)
    for other in (
        drawn(stage, _subject(slice_index=3)),
        drawn(sio.SyntheticLesionTransform(kind, n_lesions=2, run_seed=8), _subject()),
    ):
        assert not torch.equal(out["input"].data, other["input"].data)


def test_an_option_is_refused():
    with pytest.raises(ValueError, match="cyst"):
        sio.SyntheticLesionTransform("cyst")
    with pytest.raises(ValueError, match="`run_seed` is None"):
        drawn(sio.SyntheticLesionTransform(), _subject())


@GPU
def test_cuda():
    stage = sio.SyntheticLesionTransform(n_lesions=2, run_seed=7)
    assert_device_matches(stage, _subject, 1e-4, ("input", "target"))
