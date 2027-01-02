"""``PhysicsInformedMasking``: the mask of every pattern, pinned, since it decides results."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

import hashlib

from _sampling_stages import image, kspace
from spectramr_io.subjects.mri.tio_physics import LOADER_SAMPLING_PATTERNS

#: First 16 hex digits of the sha256 of the float32 mask on a 64 x 48 plane, seed 1234.
MASKS = {
    ("random_cartesian", "y"): "e4ae5fec20911f06",
    ("random_cartesian", "x"): "8eef6d9d750f8eae",
    ("variable_density_1d", "y"): "1a96c9fcfdf22f2d",
    ("variable_density_1d", "x"): "bc1d136ae3b2b4ae",
    ("sle_kappa", "y"): "49f2355af55bc2bc",
    ("sle_kappa", "x"): "bf0d669b661968f0",
    ("equispaced", "y"): "bae8533400a58e74",
    ("equispaced", "x"): "3f457beb059d589d",
}


def _mask(k, **kw):
    return sio.PhysicsInformedMasking(4, 0.08, **kw)(sio.Subject(kspace=k))["mask"].data


@pytest.mark.parametrize("line_axis", ["y", "x"])
@pytest.mark.parametrize("pattern", LOADER_SAMPLING_PATTERNS)
def test_the_mask_is_the_pinned_one(pattern, line_axis):
    mask = _mask(image((2, 64, 48, 1)), pattern=pattern, line_axis=line_axis, seed=1234)
    digest = hashlib.sha256(mask.numpy().tobytes()).hexdigest()
    assert digest[:16] == MASKS[pattern, line_axis]


def test_the_lines_follow_the_axis_and_the_seed():
    k = image((2, 64, 48, 1))
    columns = _mask(k, line_axis="x")[0, :, :, 0]
    assert (columns == columns[:1]).all() and not (columns == columns[:, :1]).all()
    assert torch.equal(columns, _mask(k, line_axis="x")[0, :, :, 0])
    assert not torch.equal(columns, _mask(k, line_axis="x", seed=1)[0, :, :, 0])


def test_the_measurement_is_the_masked_kspace():
    k = image((4, 16, 32, 1))
    stage = sio.PhysicsInformedMasking(line_axis="x")
    out = stage(sio.Subject(kspace=k))
    assert torch.equal(out["input"].data, k.data * out["mask"].data)
    assert torch.equal(out["measured_kspace"].data, out["input"].data)
    assert torch.equal(out["target"].data, k.data)
    assert float(out["realised_acceleration"]) == pytest.approx(stage.realised_acceleration(16, 32))


def test_equispaced_stays_inside_the_acquired_lines():
    k = torch.view_as_real(kspace((2, 16, 64, 1), slice(8, 56)).data).movedim(-1, 1).flatten(0, 1)
    mask = _mask(sio.ScalarImage(tensor=k.contiguous()), pattern="equispaced", line_axis="x")
    assert not mask[0, :, :8].any() and not mask[0, :, 56:].any() and mask[0, :, 8:56].any()


def test_the_record_states_the_pattern():
    record = sio.PhysicsInformedMasking(line_axis="x", seed=7).applied_record()
    assert (record["mask_seed"], record["line_axis_plane_dim"]) == ("7 + n_lines", "-1")
    sle = sio.PhysicsInformedMasking(line_axis="y", pattern="sle_kappa", seed=1234)
    assert sle.applied_record()["sle_shots"] == "not built yet"
    sle(sio.Subject(kspace=image((2, 64, 48, 1))))
    assert sle.applied_record()["sle_shots"] == "64x48: 8"
    equispaced = sio.PhysicsInformedMasking(line_axis="x", pattern="equispaced")
    assert equispaced.applied_record()["mask_seed"] == "none (no draw)"


def test_refusals():
    with pytest.raises(TypeError, match="line_axis"):
        sio.PhysicsInformedMasking()
    with pytest.raises(ValueError, match="expected 'y' or 'x'"):
        sio.PhysicsInformedMasking(line_axis="z")
    with pytest.raises(ValueError, match="sampling pattern"):
        sio.PhysicsInformedMasking(line_axis="x", pattern="nope")
    with pytest.raises(ValueError, match="integer acceleration"):
        sio.PhysicsInformedMasking(3.5, line_axis="x", pattern="equispaced")
    with pytest.raises(ValueError, match="must be even"):
        sio.PhysicsInformedMasking(line_axis="x")(sio.Subject(kspace=image((3, 16, 12, 1))))
