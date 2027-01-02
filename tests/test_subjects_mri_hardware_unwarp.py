"""``HardwareUnwarp``: an artefact file in, the corrected image and its displacement out."""

from __future__ import annotations

import pytest
from _mri_coil_cases import image_subject, sio, torch, warp_artifact
from spectramr_io.harmonic_polynomials import (
    _laplacian_matrix,
    harmonic_coefficients,
    monomial_exponents,
)

HELD = {
    "subject_id": "s9",
    "n_pairs": 1,
    "n_points": 10,
    "rms_before_mm": 1.0,
    "rms_predicted_mm": 0.5,
    "rms_after_mm": 0.4,
}


def test_zero_coefficients_leave_the_image(tmp_path):
    raw = image_subject()
    out = sio.HardwareUnwarp(warp_artifact(tmp_path / "w.json", scale=0.0))(raw)
    torch.testing.assert_close(out["input"].data, raw["input"].data, atol=1e-5, rtol=0)
    assert not out["hardware_warp_displacement"].data.any()


def test_a_warp_moves_the_image_and_keeps_its_history(tmp_path):
    raw = image_subject()
    stage = sio.HardwareUnwarp(warp_artifact(tmp_path / "w.json"), apply_jacobian=True)
    out = sio.Compose([stage])(raw)
    assert (out["input"].data - raw["input"].data).abs().max() > 0.01
    shift = out["hardware_warp_displacement"].data
    assert shift.shape == (3, *raw["input"].data.shape[1:])
    assert 0.05 < shift.abs().max() < 20
    name, args = out.applied_transforms[-1]
    assert name == "HardwareUnwarp" and args["artifact_path"] == str(tmp_path / "w.json")
    assert (stage.unit_id, stage.INVERSE_ITERATIONS) == ("unit", 6)


@pytest.mark.parametrize(
    ("fields", "kw", "match"),
    [
        ({"held_out": HELD}, {}, "hold-one-subject-out fold"),
        ({"held_out": {**HELD, "n_pairs": 0}}, {}, "held_out.n_pairs"),
        ({}, {"chunk_size": 0}, "chunk_size must be >= 1"),
        ({"basis_points_per_axis": 1}, {}, "basis_points_per_axis"),
        ({"degrees": [2]}, {}, "canonical block order"),
        ({"coeffs": [0.0]}, {}, "coeffs"),
        ({"ball_radius_mm": 0}, {}, "ball_radius_mm"),
        ({"unit_id": ""}, {}, "unit_id"),
        ({"extra": 1}, {}, "unknown keys"),
        ({"covariance": [[1.0]]}, {}, "covariance"),
        ({"constant_per_degree": {}}, {}, "constant_per_degree"),
    ],
)
def test_a_bad_artefact_or_option_is_refused(tmp_path, fields, kw, match):
    path = warp_artifact(tmp_path / "w.json", **fields)
    with pytest.raises(ValueError, match=match):
        sio.HardwareUnwarp(path, **kw)


def test_a_degree_above_four_and_an_unreadable_file_are_refused(tmp_path):
    sio.HardwareUnwarp(warp_artifact(tmp_path / "4.json", max_degree=4))
    with pytest.raises(ValueError, match="degree 5"):
        sio.HardwareUnwarp(warp_artifact(tmp_path / "5.json", max_degree=5))
    with pytest.raises(FileNotFoundError, match="hardware-warp artifact not found"):
        sio.HardwareUnwarp(tmp_path / "absent.json")
    (tmp_path / "text.json").write_text("{")
    with pytest.raises(ValueError, match="not readable JSON"):
        sio.HardwareUnwarp(tmp_path / "text.json")


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_the_polynomials_are_harmonic_and_orthonormal(degree):
    c = harmonic_coefficients(degree)
    assert c.shape == (2 * degree + 1, len(monomial_exponents(degree)))
    torch.testing.assert_close(c @ c.T, torch.eye(len(c), dtype=c.dtype))
    if degree > 1:
        assert (_laplacian_matrix(degree) @ c.T).abs().max() < 1e-12
