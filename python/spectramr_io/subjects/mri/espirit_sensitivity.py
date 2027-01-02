"""``ESPIRiTSensitivityTransform``: coil maps by ESPIRiT from the centre of a subject's k-space.

The maps are kept in memory per scan (``cache_max_mb``). ``cache_dir`` also keeps them on disk,
for sets too large for memory: one checked file per estimate, 8 bytes x coils x H x W each, never
evicted. Name a node-local directory; ``$VARS`` are expanded, so ``/scratch/$SLURM_JOB_ID/maps``
is private to a job. Off by default.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform

#: Where the calibration looks for k-space, in order. Not in ``measured_kspace``: on M4Raw
#: ``kspace`` is the repetition average, the target.
ESPIRIT_KSPACE_KEYS: tuple[str, ...] = ("kspace_raw", "kspace", "input")

#: The key a loader may have masked; the others hold fully sampled k-space.
ESPIRIT_MASKED_KEY = "input"


def _expanded(cache_dir: str | None) -> str | None:
    if cache_dir is None:
        return None
    path = os.path.expandvars(cache_dir)
    if "$" in path:
        raise ValueError(
            f"espirit_sensitivity cache_dir {cache_dir!r} names an environment variable that is "
            "not set."
        )
    return path


class ESPIRiTSensitivityTransform(NativeStage, Transform):
    """Publishes ``sensitivity_complex`` and ``sensitivity`` from an ``acs_size`` square."""

    _plane_stage = "ESPIRiTSensitivityTransform"
    LOADER_CHAIN_KWARG = "loader_chain"

    def __init__(
        self,
        acs_size: int = 24,
        kernel_size: int = 6,
        eigen_threshold: float = 0.95,
        keys: Sequence[str] = ESPIRIT_KSPACE_KEYS,
        strict: bool = True,
        cache_max_mb: float | None = None,
        loader_chain: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.acs_size = int(acs_size)
        self.kernel_size = int(kernel_size)
        self.eigen_threshold = float(eigen_threshold)
        self.keys = tuple(keys)
        self.strict = bool(strict)
        self._native_cache = native.EspiritCacheCore(
            cache_max_mb, loader_chain, _expanded(cache_dir)
        )
        self.cache_dir = self._native_cache.cache_dir
        self.loader_chain = self._native_cache.loader_chain
        self.cache_max_mb = self._native_cache.cache_max_mb

    def _plane_options(self) -> dict[str, object]:
        return {
            "acs_size": self.acs_size,
            "kernel_size": self.kernel_size,
            "eigen_threshold": self.eigen_threshold,
            "keys": tuple(self.keys),
            "strict": self.strict,
            "cache": self._native_cache,
        }

    def disk_stats(self) -> dict[str, object] | None:
        """This process's disk-cache counts, None without a ``cache_dir``."""
        return self._native_cache.disk_stats()

    @property
    def cached_scans(self) -> int:
        return self._native_cache.cached_scans()

    def applied_record(self) -> dict[str, str]:
        """The declared calibration source.

        With loader workers this main-process copy never runs; what each subject got travels
        under ``espirit_calibration_source`` and ``espirit_acs_sampled_fraction``.
        """
        if self.keys and self.keys[0] == ESPIRIT_MASKED_KEY:
            masked = "always"
        elif ESPIRIT_MASKED_KEY in self.keys:
            before = " and ".join(self.keys[: self.keys.index(ESPIRIT_MASKED_KEY)])
            masked = f"only when {before} {'is' if len(self.keys) == 2 else 'are'} absent"
        else:
            masked = "never"
        record = {
            "calibration_keys": ", ".join(self.keys),
            "calibration_window": f"centre {self.acs_size}x{self.acs_size}",
            "calibrates_from_loader_masked_input": masked,
            "map_cache_mb": f"{self.cache_max_mb:g}",
            "loader_chain": str(self.loader_chain),
        }
        return record | ({"map_cache_dir": self.cache_dir} if self.cache_dir else {})
