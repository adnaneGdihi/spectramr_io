"""The image and the gradient system that every sequence writer starts from."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io.rf_design import RFPulse
from spectramr_io.sequence_options import RASTER, raster
from spectramr_io.sequence_sampling import sampled_rows

__all__ = ["Geometry"]


@dataclass(frozen=True)
class Geometry:
    """The image and the gradient system. ``matrix`` and ``fov_mm`` are ``(y, x)``.

    ``slice_offset_mm`` moves the slice and ``read_offset_mm`` the field of view along x, by frequency offsets.
    ``excitation``, ``refocusing`` and ``inversion`` are pulses of ``rf_design`` in place of the sinc, each as long as
    ``pulse_ms``, whose passband is the slice; all but a symmetric small-tip or sinc-like pulse, and every offset, need
    ``play(pulses=FullPulses())``.

    ``partial_fourier``, ``acceleration`` and ``acs_lines`` choose the phase encodes that are played
    (``sequence_sampling.sampled_rows``), of the families that offer them."""

    matrix: tuple[int, int]
    fov_mm: tuple[float, float]
    slice_mm: float
    dwell_us: float = 20.0
    pulse_ms: float = 2.0
    max_grad_mt_m: float = 40.0
    max_slew_t_m_s: float = 150.0
    slice_offset_mm: float = 0.0
    read_offset_mm: float = 0.0
    excitation: RFPulse | None = None
    refocusing: RFPulse | None = None
    inversion: RFPulse | None = None
    partial_fourier: float = 1.0
    acceleration: int = 1
    acs_lines: int = 0

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.slice_offset_mm, self.read_offset_mm)):
            raise ValueError("slice_offset_mm and read_offset_mm must be finite")
        for name in ("excitation", "refocusing", "inversion"):
            self._fits(name, getattr(self, name))
        if len(self.matrix) != 2 or any(int(n) != n or n < 2 or n % 2 for n in self.matrix):
            raise ValueError(f"matrix must be two even numbers, got {self.matrix}")
        lengths = (*self.fov_mm, self.slice_mm, self.dwell_us, self.max_grad_mt_m)
        if len(self.fov_mm) != 2 or not all(v > 0 for v in (*lengths, self.max_slew_t_m_s)):
            raise ValueError(f"every length, dwell and gradient limit must be positive: {self}")
        if raster("pulse_ms", self.pulse_ms) % (2 * RASTER):
            raise ValueError(f"pulse_ms must be a multiple of 0.02 ms, got {self.pulse_ms}")
        self.rows()

    def rows(self) -> list[int]:
        """The rows of the matrix that are played, in rising order."""
        return sampled_rows(
            self.matrix[0], self.partial_fourier, self.acceleration, self.acs_lines
        )

    def _fits(self, name: str, pulse: Any) -> None:
        if pulse is None:
            return
        if not isinstance(pulse, RFPulse):
            raise TypeError(f"{name} must be an RFPulse of rf_design, got {type(pulse).__name__}")
        if not math.isclose(pulse.duration_s * 1e3, self.pulse_ms, rel_tol=1e-9):
            raise ValueError(
                f"{name} lasts {pulse.duration_s * 1e3:g} ms and pulse_ms is {self.pulse_ms:g}"
            )
        step = pulse.dt_s * 1e6
        if abs(step - round(step)) > 1e-6 or round(step) < 1:
            raise ValueError(f"{name}: samples of {step:g} us are not on the 1 us raster")
