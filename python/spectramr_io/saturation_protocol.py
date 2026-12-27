"""What a saturation scan plays: the train and the readout of ``saturation_scan``. SIMULATED."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from spectramr_io.sequence_encoding import Encoding, encode
from spectramr_io.sequence_library import write_sequence

__all__ = ["Readout", "SaturationTrain"]

#: Equal steps of a Gaussian pulse, which is cut at three standard deviations.
_STEPS = 32
#: What ``Readout`` and the maps give the sequence.
_OWN = {"matrix", "fov_mm", "slice_mm", "tr_ms", "te_ms", "flip_deg"}


@dataclass(frozen=True)
class SaturationTrain:
    """``pulses`` pulses of ``pulse_ms``, ``gap_ms`` apart, then a spoiler and ``delay_ms`` to the
    excitation. ``b1_ut`` is the root mean square over one pulse, in microtesla. ``shape`` is ``block``
    or ``gaussian``. The pulses keep one phase; nothing is spoiled between them."""

    b1_ut: float
    pulse_ms: float
    pulses: int = 1
    gap_ms: float = 0.0
    shape: str = "block"
    delay_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.shape not in ("block", "gaussian"):
            raise ValueError(f"unknown shape {self.shape!r}; known: ['block', 'gaussian']")
        if isinstance(self.pulses, bool) or not isinstance(self.pulses, int) or self.pulses < 1:
            raise ValueError(f"pulses must be a positive int, got {self.pulses!r}")
        for name in ("b1_ut", "pulse_ms"):
            if not (math.isfinite(v := getattr(self, name)) and v > 0):
                raise ValueError(f"{name} must be positive, got {v!r}")
        for name in ("gap_ms", "delay_ms"):
            if not (math.isfinite(v := getattr(self, name)) and v >= 0):
                raise ValueError(f"{name} must not be negative, got {v!r}")
        if self.pulses == 1 and self.gap_ms:
            raise ValueError("gap_ms needs more than one pulse")

    @property
    def duration_ms(self) -> float:
        return self.pulses * self.pulse_ms + (self.pulses - 1) * self.gap_ms

    def steps(self) -> list[float]:
        """Relative amplitudes of equal steps of one pulse, root mean square 1."""
        if self.shape == "block":
            return [1.0]
        at = [((i + 0.5) / _STEPS - 0.5) * 6.0 for i in range(_STEPS)]
        raw = [math.exp(-0.5 * x * x) for x in at]
        rms = math.sqrt(sum(v * v for v in raw) / _STEPS)
        return [v / rms for v in raw]


@dataclass(frozen=True)
class Readout:
    """How an image is read. ``gradient_echo``: a train before every line, the magnetisation in its
    steady state (give ``dummies``, as for any play). ``echo_planar``: one train and one excitation per
    image, images ``tr_ms`` apart, the first from equilibrium, each starting with what the one before
    left. ``lines`` are the phase encodes that are read (None: all); ``sequence`` holds further options
    of the family of ``sequence_library``."""

    family: str
    matrix: tuple[int, int]
    tr_ms: float
    te_ms: float
    flip_deg: float
    lines: Sequence[int] | None = None
    sequence: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in ("gradient_echo", "echo_planar"):
            raise ValueError(
                f"unknown family {self.family!r}; known: ['echo_planar', 'gradient_echo']"
            )
        if "partitions" in self.sequence:
            raise ValueError("saturation: a 3-D readout is not served")
        if self.family == "echo_planar" and "dummies" in self.sequence:
            raise ValueError("echo_planar excites once per image: it takes no dummies")
        # tr_ms in an echo-planar file would add excitations that the cycle does not know of.
        if twice := sorted(_OWN & set(self.sequence)):
            raise ValueError(f"sequence must not hold {twice}: the readout and the maps set them")
        if self.lines is not None:
            lines = [int(v) for v in self.lines]
            ny = self.matrix[0]
            if not lines or len(set(lines)) != len(lines) or not set(lines) <= set(range(ny)):
                raise ValueError(f"lines must be distinct phase encodes of 0 to {ny - 1}")

    @property
    def steady(self) -> bool:
        """Whether every image is in its steady state; else one follows the other."""
        return self.family == "gradient_echo"

    def encoding(self, fov_mm: tuple[float, float], slice_mm: float) -> Encoding:
        # The time between echo-planar images is that of the cycle, not of the file.
        tr = {"tr_ms": self.tr_ms} if self.steady else {}
        return encode(write_sequence(
            self.family, matrix=self.matrix, fov_mm=fov_mm, slice_mm=slice_mm,
            te_ms=self.te_ms, flip_deg=self.flip_deg, **tr, **self.sequence,
        ))  # fmt: skip
