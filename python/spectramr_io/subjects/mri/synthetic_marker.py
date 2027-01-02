"""``SyntheticMarkerTransform`` (Rust ``transforms::project::marker``)."""

from __future__ import annotations

from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = ["SyntheticMarkerTransform"]


class SyntheticMarkerTransform(NativeStage, Transform):
    """Add a ``marker`` image on the grid of ``input``: ``num_markers`` Gaussian dots at random places
    of the plane, ``amplitude`` times the input's largest magnitude high.

    The places follow from ``seed``, or from ``run_seed`` and the subject's file and slice.
    """

    _plane_stage = "SyntheticMarkerTransform"

    def __init__(
        self,
        num_markers: int = 8,
        sigma_px: float = 2.0,
        amplitude: float = 0.5,
        seed: int | None = None,
        run_seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if num_markers < 1:
            raise ValueError(f"num_markers must be >= 1; got {num_markers}")
        if sigma_px <= 0 or amplitude <= 0:
            raise ValueError(f"sigma_px and amplitude must be > 0; got {sigma_px}, {amplitude}")
        self.num_markers = int(num_markers)
        self.sigma_px = float(sigma_px)
        self.amplitude = float(amplitude)
        self.seed = seed
        self.run_seed = run_seed
