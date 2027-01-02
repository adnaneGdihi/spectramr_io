"""``DigitalTwinDegradation`` (Rust ``transforms::project::digital_twin``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from spectramr_io import _native as native
from spectramr_io.subjects.mri.pe_axis import check_pe_axis
from spectramr_io.subjects.mri.voxel_spacing import VOXEL_SPACING_KEY, batch_voxel_spacing
from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = ["DigitalTwinDegradation"]

#: The stamp of a padded slice's own extent.
_EXTENT = "acquired_extent"


class DigitalTwinDegradation(Transform):
    """Corrupt the subject's k-space by a chain of scanner errors and serve it as ``input``; the clean
    k-space becomes ``target`` when there is none. SIMULATED.

    ``plan_stages`` are ``(stage, severity in [0, 1])`` in the order motion, b0_distortion,
    gradient_nonlinearity, magic_angle, b1, b0, gibbs, chemical_shift, eddy_current, spike_noise,
    rf_zipper, noise, undersampling, rf_crosstalk; ``noise`` always runs, so it must be listed.
    ``plan_levels`` sets what full severity means (``max_translation_mm``, ``snr_min``, ...), by
    the names of ``gpu_twin.degrade_twin``. Motion in mm needs the voxel size: the level
    ``motion_voxel_mm``, or each subject's stamp ``voxel_spacing_mm``. ``pe_axis`` is ``"W"`` or
    ``"H"``. The draws follow from ``run_seed`` and the subject's file and slice.
    """

    _plane_options = NativeStage._plane_options
    #: The stage embeds no markers.
    degradation_only = True

    def __init__(
        self,
        plan_stages: Sequence[tuple[str, float]],
        plan_levels: Mapping[str, Any] | None = None,
        *,
        pe_axis: str,
        run_seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # On the instance, not a NativeStage: a chain then runs apply_transform, which reads
        # the per-sample voxel size.
        self._plane_stage = "DigitalTwinDegradation"
        self.pe_axis = check_pe_axis(pe_axis)
        self.run_seed = run_seed
        self.plan_stages = [(str(name), float(severity)) for name, severity in plan_stages]
        self.plan_levels = dict(plan_levels or {})

    def apply_transform(self, subject: Any) -> Any:
        overrides = None
        if any(name == "motion" for name, _ in self.plan_stages):
            voxel_mm = self._motion_voxel_mm(subject)
            if voxel_mm != self.plan_levels.get("motion_voxel_mm"):
                overrides = {"plan_levels": {**self.plan_levels, "motion_voxel_mm": voxel_mm}}
        return native.plane_stage_apply(self, subject, overrides)

    _plane_native_apply = apply_transform

    def apply_device_batch(self, batch: Mapping[str, Any], source: Any) -> dict[str, Any]:
        """The stage on a collated CUDA batch, each item at its own voxel size. The two stamps it reads
        are host values: ``source``'s, or the batch's own, which waits for the device."""
        from spectramr_io import gpu_stage

        stamps = {k: source.get(k, batch[k]) for k in (VOXEL_SPACING_KEY, _EXTENT) if k in batch}
        if isinstance(stamps.get(_EXTENT), torch.Tensor):
            stamps[_EXTENT] = stamps[_EXTENT].cpu()
        n = next(len(v["data"]) for v in batch.values() if isinstance(v, Mapping) and "data" in v)
        options = self._plane_options()
        items = [{**options, "plan_levels": levels} for levels in self._levels(stamps, n)]
        done = gpu_stage.stage(self._plane_stage, {**batch, **stamps}, items)
        return {**done, **{k: batch[k] for k in stamps}}

    def _levels(self, stamps: Any, n: int) -> list[dict[str, Any]]:
        """Each of the ``n`` items' levels, its motion converted with its own voxel size."""
        if all(name != "motion" for name, _ in self.plan_stages):
            return [self.plan_levels] * n
        rows = batch_voxel_spacing(stamps)
        items = [{} if rows is None else {VOXEL_SPACING_KEY: rows[i : i + 1]} for i in range(n)]
        return [{**self.plan_levels, "motion_voxel_mm": self._motion_voxel_mm(s)} for s in items]

    def _motion_voxel_mm(self, subject: Any) -> float:
        """The mean in-plane voxel size the motion of ``subject`` is converted with. On the device
        ``subject`` holds the item's voxel size stamp only."""
        if "motion_voxel_mm" in self.plan_levels:
            return float(self.plan_levels["motion_voxel_mm"])
        rows = batch_voxel_spacing(subject)
        if rows is None:
            raise ValueError(
                "DigitalTwinDegradation: motion is in mm and the voxel size is unknown; set the "
                f"level motion_voxel_mm or stamp the subject's {VOXEL_SPACING_KEY}"
            )
        row_mm, col_mm = rows[0].tolist()
        return 0.5 * (row_mm + col_mm)

    def applied_record(self) -> dict[str, Any]:
        """The declared axis and seed, for the provenance of a sample. An SNR in dB is a power
        ratio."""
        return {
            "pe_axis": self.pe_axis,
            "snr_convention": "power_db",
            "seed_stream": "data_sample",
            "run_seed": self.run_seed,
        }
