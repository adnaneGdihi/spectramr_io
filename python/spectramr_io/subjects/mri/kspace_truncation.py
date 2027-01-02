"""``KSpaceTruncation``: every image on a smaller in-plane grid (Rust
``transforms::project::truncation``)."""

from __future__ import annotations

from spectramr_io.subjects.transform import NativeStage, Transform


class KSpaceTruncation(NativeStage, Transform):
    """Keep the centred ``size`` window of k-space, which lowers the in-plane resolution.

    With ``kspace_dataset`` the images ``input``, ``target``, ``kspace`` and ``measured_kspace``
    hold k-space and are cut as they are; every other image is resampled through its Fourier
    transform, and a label map there is refused.
    """

    _plane_stage = "KSpaceTruncation"

    def __init__(self, size: tuple[int, int], kspace_dataset: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self.size = (int(size[0]), int(size[1]))
        self.kspace_dataset = bool(kspace_dataset)
        if min(self.size) < 1:
            raise ValueError(f"kspace_truncation must be two positive integers, got {size}")
