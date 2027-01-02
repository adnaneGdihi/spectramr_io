"""``OperatorConsistentAugmentation`` from ``sio``."""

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

COV = torch.eye(4, dtype=torch.complex64) * 2
COV[0, 1], COV[1, 0] = 0.5j, -0.5j


def _stage(groups=("flip_pe", "shift"), cov=COV, sigma=0.1, **options):
    options = {"pe_axis": "W", "run_seed": 7, **options}
    return sio.OperatorConsistentAugmentation(groups, cov, sigma, **options)


def _subject(**entries):
    k = rand(8, 16, 12, 3)
    k[:, ::2] = 0
    maps = rand(4, 16, 12, 3, seed=5, dtype=torch.complex64)
    return subject(kspace=k, sensitivity_complex=maps / maps.norm(dim=0), **entries)


def test_the_measurement_keeps_its_mask_and_follows_the_sample():
    stage = _stage()
    out = alone_and_in_compose(stage, _subject)
    k = out["kspace"].data
    assert k.shape == (8, 16, 12, 3)
    assert not k[:, ::2].any() and k[:, 1::2].all()
    assert out["operator_consistent_augmentation_record"].startswith("group=")
    assert not torch.equal(k, drawn(stage, _subject(slice_index=3))["kspace"].data)


def test_only_the_shape_of_the_covariance_counts():
    a, b = (drawn(_stage(cov=c), _subject())["kspace"].data for c in (COV, COV * 9))
    torch.testing.assert_close(a, b)


def test_the_record_declares_the_stage():
    record = _stage().applied_record()
    assert record["groups"] == ["flip_pe", "shift"] and record["pe_axis"] == "W"
    assert record["noise_covariance"] == "custom" and record["randomness"] == "train_only"


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"groups": ()}, ValueError, "at least one grid element"),
        ({"groups": ("rot45",)}, ValueError, "rot45"),
        ({"sigma": None}, ValueError, "sigma is required"),
        ({"max_shift": 0}, ValueError, "max_shift must be >= 1"),
        ({"source_key": "other"}, ValueError, "must be one of kspace_keys"),
        ({"pe_axis": "D"}, ValueError, "pe_axis must be one of"),
        ({"cov": COV.real}, TypeError, "must be complex"),
        ({"cov": COV[:2]}, ValueError, "square matrix"),
        ({"cov": -COV}, ValueError, "not positive definite"),
    ],
)
def test_an_option_is_refused(options, error, message):
    with pytest.raises(error, match=message):
        _stage(**options)


@GPU
@pytest.mark.parametrize("group", ["flip_pe", "flip_ro", "shift"])
def test_cuda(group):
    assert_device_matches(_stage((group,)), _subject, 1e-4, ("kspace", "sensitivity_complex"))
