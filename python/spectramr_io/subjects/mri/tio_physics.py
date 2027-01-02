"""``PhysicsInformedMasking``: retrospective Cartesian undersampling of multi-coil k-space."""

from __future__ import annotations

from typing import Final

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform

#: SLE parameter of ``sle_kappa`` (Hausdorff dimension 1.25).
SLE_KAPPA: Final = 2.0

#: Decay exponent of the 1-D variable-density line PDF, ``(1 - |k|/k_max)^p``.
VD_DENSITY_POWER: Final = 2.0

#: What each pattern draws outside the centre band, as the record states it.
_PATTERN_RECORD: Final[dict[str, str]] = {
    "random_cartesian": "uniform_random_outer_lines",
    "variable_density_1d": "variable_density_1d_outer_lines",
    "sle_kappa": "acs_lines_plus_mirrored_multishot_sle_kappa_points",
    "equispaced": "every_rth_line_from_line_0_inside_the_acquired_window",
}

LOADER_SAMPLING_PATTERNS: Final[tuple[str, ...]] = tuple(_PATTERN_RECORD)

#: Record entries a pattern states differently from the random line mask.
_PATTERN_OVERRIDES: Final[dict[str, dict[str, str]]] = {
    "equispaced": {
        "acceleration_applies_to": "acquired_lines (the ACS block is added on top)",
        "mask_seed": "none (no draw)",
        "realised_acceleration_counts": "acquired lines / sampled lines",
    },
}


class PhysicsInformedMasking(NativeStage, Transform):
    """k-space times a line mask: a fully sampled centre band plus outer lines at ``acceleration``.

    Writes ``input`` and ``measured_kspace`` (the masked k-space), ``target``, ``mask`` and
    ``realised_acceleration``. ``line_axis`` says what the lines index and has no default, since
    the phase-encode axis differs by dataset: ``y`` for the rows of the ``(H, W)`` plane (dim -2),
    ``x`` for its columns (dim -1). ``pattern`` is one of :data:`LOADER_SAMPLING_PATTERNS`. The
    mask is fixed per shape by ``seed``; ``equispaced`` follows the lines each subject acquired.
    """

    _plane_stage = "PhysicsInformedMasking"

    def __init__(
        self,
        acceleration: float = 4,
        center_fraction: float = 0.08,
        *,
        line_axis: str,
        pattern: str = "random_cartesian",
        seed: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.acceleration = acceleration
        self.center_fraction = center_fraction
        self.line_axis = line_axis
        self.pattern = pattern
        self.seed = int(seed)
        self.args_names = ["acceleration", "center_fraction", "line_axis", "pattern", "seed"]
        # The one per-shape mask cache, shared by every call.
        self._native_mask = native.LoaderMaskCore(
            float(acceleration), float(center_fraction), line_axis, pattern, self.seed
        )

    def _plane_options(self) -> dict[str, object]:
        return {"mask": self._native_mask}

    def realised_acceleration(self, width: int, height: int) -> float:
        """Lines over sampled lines of a fully acquired ``(width, height)`` plane."""
        return self._native_mask.realised(width, height)

    def applied_record(self) -> dict[str, str]:
        """What the mask does beyond the arguments, for provenance."""
        record = {
            "pattern": _PATTERN_RECORD[self.pattern],
            "acceleration_applies_to": "non_acs_lines",
            "masks": "measured_kspace where the item serves it, else kspace_raw, else kspace",
            "mask_seed": f"{self.seed} + n_lines",
            "line_axis": self.line_axis,
            "line_axis_plane_dim": "-2" if self.line_axis == "y" else "-1",
        }
        if self.pattern == "variable_density_1d":
            record["density_power"] = str(VD_DENSITY_POWER)
        if self.pattern == "sle_kappa":
            record["acceleration_applies_to"] = "non_acs_samples (same count as the line mask)"
            record["sle_kappa"] = str(SLE_KAPPA)
            record["sle_shots"] = (
                ", ".join(f"{w}x{h}: {n}" for (w, h), n in self._native_mask.shots())
                or "not built yet"
            )
        return record | _PATTERN_OVERRIDES.get(self.pattern, {})
