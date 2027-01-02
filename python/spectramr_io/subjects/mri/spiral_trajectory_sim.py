"""``MRFSpiralTrajectorySimulation``: an image seen through a window of rotated spiral interleaves."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io import _native as native
from spectramr_io.subjects.mri.spiral_rotation import ROTATION_SCHEDULES, rotation_angles
from spectramr_io.subjects.transform import NativeStage, Transform


class MRFSpiralTrajectorySimulation(NativeStage, Transform):
    """``input`` is rebuilt from its samples on the first ``frames_per_input`` interleaves.

    An MR fingerprinting scan plays one interleaf per timepoint, turned by ``schedule``:
    ``golden_angle``, ``linear`` or ``random`` (from ``seed``). The density compensation takes
    ``dcf_iterations`` steps. The image before the simulation is kept as ``target`` when the subject
    has none.
    """

    _plane_stage = "MRFSpiralTrajectorySimulation"

    def __init__(
        self,
        *,
        schedule: str,
        n_timepoints: int,
        seed: int,
        frames_per_input: int,
        n_interleaves: int = 48,
        dcf_iterations: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if schedule not in ROTATION_SCHEDULES:
            raise ValueError(f"schedule={schedule!r} is not one of {ROTATION_SCHEDULES}.")
        if n_timepoints is None or int(n_timepoints) < 1:
            raise ValueError(f"n_timepoints must be a positive int, got {n_timepoints!r}.")
        if seed is None:
            raise ValueError("seed is required to fix the spiral rotation schedule.")
        if not 1 <= int(frames_per_input) <= int(n_timepoints):
            raise ValueError(
                f"frames_per_input={frames_per_input} must lie in [1, n_timepoints={n_timepoints}]."
            )
        if int(n_interleaves) < 1 or int(dcf_iterations) < 1:
            raise ValueError("n_interleaves and dcf_iterations must be positive.")
        self.schedule = schedule
        self.n_timepoints = int(n_timepoints)
        self.seed = int(seed)
        self.frames_per_input = int(frames_per_input)
        self.n_interleaves = int(n_interleaves)
        self.dcf_iterations = int(dcf_iterations)
        self.args_names = (
            "schedule",
            "n_timepoints",
            "seed",
            "frames_per_input",
            "n_interleaves",
            "dcf_iterations",
        )
        angles = rotation_angles(schedule, self.n_timepoints, self.n_interleaves, self.seed)
        self.window_angles = angles[: self.frames_per_input]
        self._native_core = native.MRFSpiralCore(
            self.window_angles.tolist(), self.n_interleaves, self.dcf_iterations
        )

    def _plane_options(self) -> dict[str, object]:
        return {"windows": self._native_core}

    def applied_record(self) -> dict[str, Any]:
        """The window for provenance; ``num_turns_by_size`` stays empty until a size is asked."""
        n = self.frames_per_input
        return {
            "schedule": self.schedule,
            "window": [0, n],
            "first_angles_deg": [round(math.degrees(float(a)), 4) for a in self.window_angles[:8]],
            "nominal_acceleration": self.n_interleaves / n,
            "num_turns_by_size": {},
        }
