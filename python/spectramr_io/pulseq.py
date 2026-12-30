"""Pulseq ``.seq`` files (1.4.x and 1.5.x text): read, timeline, and the spin-echo writer.

k, b, TE and TR come from the played events only; labels and definitions are reported, never
used. A file the reader cannot honour raises and names the item and line.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.sequence_blocks import GAMMA_HZ_PER_T

__all__ = ["AdcEvent", "PulseqSequence", "SpinEchoProtocol", "read_pulseq", "write_spin_echo"]


@dataclass(frozen=True)
class SpinEchoProtocol:
    """A Cartesian spin echo with an optional diffusion pair on ``b_axis``.

    ``matrix`` is ``(ny, nx)``, ``fov_mm`` ``(fy, fx)``; ``lines`` are phase-encode rows in play
    order (row ``ny // 2`` is ky = 0); ``b_value`` is in s/mm^2, computed back from the gradients.
    ``pulse_ms`` is the length of both pulses: a longer one selects a thinner slice within ``max_grad_mt_m``.
    """

    tr_ms: float
    te_ms: float
    matrix: tuple[int, int]
    fov_mm: tuple[float, float]
    slice_mm: float
    dwell_us: float
    lines: Sequence[int]
    dummies: int = 4
    b_value: float = 0.0
    b_axis: str = "x"
    max_grad_mt_m: float = 40.0
    max_slew_t_m_s: float = 150.0
    pulse_ms: float = 3.0


@dataclass(frozen=True)
class AdcEvent:
    """One readout: times in s from the sequence start, ``k`` ``(n_samples, 3)`` in cycles/m,
    ``b`` in s/mm^2 from excitation to echo, ``b_tensor`` ``(3, 3)``."""

    repetition: int
    t_excitation_s: float
    t_refocusing_s: float | None
    te_s: float
    tr_s: float
    flip_excitation_deg: float
    flip_refocusing_deg: float
    sample_times_s: np.ndarray
    k: np.ndarray
    b: float
    b_tensor: np.ndarray
    labels: dict[str, int]


@dataclass(frozen=True)
class PulseqSequence:
    """A parsed ``.seq``. ``signature`` is ``"verified"`` or ``"absent"``."""

    version: tuple[int, int, int]
    definitions: dict[str, str]
    signature: str
    md5: str
    n_blocks: int
    duration_s: float
    native: Any = field(repr=False, compare=False)
    #: What is transverse when an excitation starts is taken as gone.
    ideal_spoiling: bool = False
    #: Gradients of x, y and z over those of the file (``gradient_gain``).
    gradient_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def timeline(self) -> list[AdcEvent]:
        """One :class:`AdcEvent` per ADC in play order."""
        return [AdcEvent(**e) for e in self.native.events()]

    def gradients(
        self, dt_s: float = 1e-5, *, start_s: float = 0.0, duration_s: float | None = None
    ) -> np.ndarray:
        """``(n, 3)`` gradients in T/m as designed, at ``start_s + i dt_s`` up to and including
        ``start_s + duration_s`` (by default the end of the sequence). A sample between two corners
        of the waveform is on the line between them, one between two samples may miss a corner:
        ``dt_s`` should divide the file's gradient raster."""
        if duration_s is None:
            duration_s = self.duration_s - start_s
        if not (dt_s > 0 and duration_s >= 0 and duration_s < float("inf")):
            raise ValueError(f"dt_s must be positive and duration_s >= 0, got {dt_s}, {duration_s}")
        n = int(duration_s / dt_s + 1e-6) + 1
        return self.native.gradients(start_s, dt_s, n) / GAMMA_HZ_PER_T


def read_pulseq(
    source: str | os.PathLike[str] | bytes, *, ideal_spoiling: bool = False
) -> PulseqSequence:
    """Read a text ``.seq`` from a path or from its bytes.

    With ``ideal_spoiling`` a play of it takes the transverse magnetisation left at each excitation as
    gone, as the closed forms do: no scanner does, but a short TR then needs few states. The closed forms, which
    refuse a sequence that leaves much of it, then serve it.
    """
    if not isinstance(ideal_spoiling, bool):
        raise TypeError(f"ideal_spoiling must be a bool, got {ideal_spoiling!r}")
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, (str, os.PathLike)):
        data = Path(source).read_bytes()
    else:
        raise TypeError(f"source must be a path or bytes, got {type(source).__name__}")
    seq = _native.pulseq_read(data, ideal_spoiling)
    return PulseqSequence(
        version=seq.version,
        definitions=seq.definitions,
        signature=seq.signature,
        md5=seq.md5,
        n_blocks=seq.n_blocks,
        duration_s=seq.duration_s,
        native=seq,
        ideal_spoiling=ideal_spoiling,
    )


def write_spin_echo(protocol: SpinEchoProtocol) -> str:
    """The text of a signed 1.5.0 ``.seq`` playing ``protocol``."""
    p = protocol
    return _native.pulseq_write_spin_echo(
        p.tr_ms,
        p.te_ms,
        tuple(p.matrix),
        tuple(p.fov_mm),
        p.slice_mm,
        p.dwell_us,
        [int(x) for x in p.lines],
        p.dummies,
        p.b_value,
        p.b_axis,
        p.max_grad_mt_m,
        p.max_slew_t_m_s,
        p.pulse_ms,
    )
