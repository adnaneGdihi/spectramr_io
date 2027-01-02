"""``HardwareUnwarp``: an image corrected for a scanner's calibrated gradient nonlinearity.

The artefact's coefficients were fitted in the SVD null space of ``harmonic_coefficients``, so the
basis is rebuilt from that null space, by a fixed-order Householder QR in Rust: ``torch.linalg.qr``
gives other bits on AVX2 than on AVX-512. The null space itself is the same on every node only up
to degree 4; a higher degree is refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spectramr_io import _native as native
from spectramr_io.harmonic_polynomials import (
    harmonic_coefficients,
    monomial_exponents,
)
from spectramr_io.subjects.mri.hardware_warp_artifact import load_artifact
from spectramr_io.subjects.transform import NativeStage, Transform


def _blocks(artifact: dict[str, Any]) -> list[tuple[list, list[float], list[float]]]:
    """Per degree, in the artefact's canonical block order: exponents, the Rust-built
    orthonormalised polynomials, and that block's ``2l + 1`` artefact coefficients."""
    blocks, start = [], 0
    for degree in range(artifact["min_degree"], artifact["max_degree"] + 1):
        exps = monomial_exponents(degree).tolist()
        poly = native.plane_harmonic_block(
            artifact["basis_points_per_axis"],
            float(artifact["ball_radius_mm"]),
            exps,
            harmonic_coefficients(degree).flatten().tolist(),
        )
        n = 2 * degree + 1
        coeffs = [float(c) for c in artifact["coeffs"][start : start + n]]
        blocks.append((exps, poly, coeffs))
        start += n
    return blocks


class HardwareUnwarp(NativeStage, Transform):
    """Pulls ``image_key`` back through the warp of the JSON artefact at ``artifact_path``.

    :mod:`~spectramr_io.subjects.mri.hardware_warp_artifact` states the file. ``apply_jacobian``
    also scales by the local change of volume; the displacement is stored in ``displacement_key``.
    """

    _plane_stage = "HardwareUnwarp"
    #: Fixed-point iterations of the inverse map.
    INVERSE_ITERATIONS = 6

    def __init__(
        self,
        artifact_path: str | Path,
        image_key: str = "input",
        apply_jacobian: bool = False,
        displacement_key: str = "hardware_warp_displacement",
        chunk_size: int = 65536,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        artifact = load_artifact(artifact_path)
        if artifact["held_out"] is not None:
            raise ValueError(
                f"{artifact_path} is a hold-one-subject-out fold (held out "
                f"{artifact['held_out']['subject_id']}); calibrate without data.split to "
                "produce the warp that images are corrected with"
            )
        self.artifact_path = str(artifact_path)
        self.unit_id = artifact["unit_id"]
        self.software_version = artifact["software_version"]
        self.image_key = image_key
        self.apply_jacobian = bool(apply_jacobian)
        self.displacement_key = displacement_key
        self.chunk_size = int(chunk_size)
        self._blocks = _blocks(artifact)
        self._center = [float(c) for c in artifact["center_mm"]]
        self.args_names = ["artifact_path", "image_key", "apply_jacobian", "displacement_key"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "image_key": self.image_key,
            "apply_jacobian": self.apply_jacobian,
            "displacement_key": self.displacement_key,
            "chunk_size": self.chunk_size,
            "blocks": self._blocks,
            "center": self._center,
        }
