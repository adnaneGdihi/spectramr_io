"""The hardware-warp artefact: the JSON file a gradient-nonlinearity calibration writes.

Its ``coeffs`` weigh the gradients of harmonic polynomials, orthonormalised on a grid of
``basis_points_per_axis`` per axis in the ball of ``ball_radius_mm``, in blocks of ``2l + 1`` per
degree. The field ``v`` they give is the *observed-to-true* displacement: a voxel observed at
scanner position ``x`` holds tissue whose true position is ``x + v(x)``. So a correction reads the
observed image at the ``x`` solving ``x + v(x) = r``, which is ``r - v(r)`` to first order, never
at ``r + v(r)``. Positions are RAS millimetres relative to ``center_mm``.

``held_out`` is ``null`` for a fit on every pair; a hold-one-subject-out fold sets it, and such an
artefact is a fold's evidence, which :class:`HardwareUnwarp` refuses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spectramr_io.json_checks import (
    finite_floats,
    int_at_least,
    nonempty_str,
    positive,
    read_json,
    require_keys,
    write_json,
)

ARTIFACT_KEYS: frozenset[str] = frozenset(
    {
        "unit_id",
        "software_version",
        "min_degree",
        "max_degree",
        "ball_radius_mm",
        "center_mm",
        "basis_points_per_axis",
        "coeffs",
        "degrees",
        "covariance",
        "constant_per_degree",
        "n_pairs",
        "held_out",
    }
)
HELD_OUT_KEYS: frozenset[str] = frozenset(
    {"subject_id", "n_pairs", "n_points", "rms_before_mm", "rms_predicted_mm", "rms_after_mm"}
)


def validate_artifact(artifact: Any) -> dict[str, Any]:
    """Return ``artifact`` when it satisfies the artifact contract; raise ``ValueError`` otherwise.

    ``degrees`` must be the canonical block order -- ``2l + 1`` entries of each degree from
    ``min_degree`` to ``max_degree`` -- because that is the order the basis
    assigns to ``coeffs``; anything else would silently pair coefficients with the wrong fields.
    """
    require_keys(artifact, ARTIFACT_KEYS, "artifact")
    nonempty_str(artifact["unit_id"], "artifact unit_id")
    nonempty_str(artifact["software_version"], "artifact software_version")
    lo = int_at_least(artifact["min_degree"], 1, "artifact min_degree")
    hi = int_at_least(artifact["max_degree"], lo, "artifact max_degree")
    positive(artifact["ball_radius_mm"], "artifact ball_radius_mm")
    finite_floats(artifact["center_mm"], 3, "artifact center_mm")
    int_at_least(artifact["basis_points_per_axis"], 2, "artifact basis_points_per_axis")
    int_at_least(artifact["n_pairs"], 0, "artifact n_pairs")
    expected_degrees = [d for d in range(lo, hi + 1) for _ in range(2 * d + 1)]
    if list(artifact["degrees"]) != expected_degrees:
        raise ValueError(
            f"artifact degrees must be the canonical block order {expected_degrees}, "
            f"got {artifact['degrees']}"
        )
    n = len(expected_degrees)
    finite_floats(artifact["coeffs"], n, "artifact coeffs")
    cov = artifact["covariance"]
    if cov is not None:
        if not isinstance(cov, list) or len(cov) != n:
            raise ValueError(f"artifact covariance must be null or a {n}x{n} matrix")
        for row in cov:
            finite_floats(row, n, "artifact covariance row")
    constants = artifact["constant_per_degree"]
    if not isinstance(constants, dict) or set(constants) != {str(d) for d in range(lo, hi + 1)}:
        raise ValueError(
            f"artifact constant_per_degree must carry exactly the degrees {lo}..{hi} as strings"
        )
    if min(finite_floats(list(constants.values()), None, "artifact constant_per_degree")) < 0:
        raise ValueError("artifact constant_per_degree has a negative entry")
    if artifact["held_out"] is not None:
        _validate_held_out(artifact["held_out"])
    return artifact


def _validate_held_out(held: Any) -> None:
    require_keys(held, HELD_OUT_KEYS, "artifact held_out")
    nonempty_str(held["subject_id"], "artifact held_out.subject_id")
    for key in ("n_pairs", "n_points"):
        int_at_least(held[key], 1, f"artifact held_out.{key}")
    rms = [held[k] for k in ("rms_before_mm", "rms_predicted_mm", "rms_after_mm")]
    if min(finite_floats(rms, 3, "artifact held_out rms")) < 0:
        raise ValueError("artifact held_out rms values must be non-negative")


def identity_artifact(
    *,
    min_degree: int,
    max_degree: int,
    ball_radius_mm: float,
    basis_points_per_axis: int,
    unit_id: str,
    software_version: str,
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """An identity-warp artifact (every coefficient zero, ``n_pairs`` 0), for pipelines with no calibration."""
    degrees = [d for d in range(min_degree, max_degree + 1) for _ in range(2 * d + 1)]
    return validate_artifact(
        {
            "unit_id": unit_id,
            "software_version": software_version,
            "min_degree": int(min_degree),
            "max_degree": int(max_degree),
            "ball_radius_mm": float(ball_radius_mm),
            "center_mm": [float(c) for c in center_mm],
            "basis_points_per_axis": int(basis_points_per_axis),
            "coeffs": [0.0] * len(degrees),
            "degrees": degrees,
            "covariance": None,
            "constant_per_degree": {str(d): 0.0 for d in range(min_degree, max_degree + 1)},
            "n_pairs": 0,
            "held_out": None,
        }
    )


def write_artifact(artifact: dict[str, Any], path: Path | str) -> Path:
    """Validate and write the artifact as JSON, creating parent directories. Returns the path."""
    return write_json(validate_artifact(artifact), path)


def load_artifact(path: Path | str) -> dict[str, Any]:
    """Read and validate an artifact JSON."""
    return validate_artifact(read_json(path, "hardware-warp artifact"))
