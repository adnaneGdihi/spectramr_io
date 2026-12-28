"""What a sequence asks of the scanner and the patient: its largest gradient, slew rate and B1, an estimate of nerve
stimulation and the exposure to RF, and a refusal beyond limits of the caller's.

**Research estimates, not a safety check** (``sequence_safety``): nothing here clears a sequence for use on a person or an
animal, and a sequence within the limits is not thereby safe. Only the scanner's own monitor decides."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from spectramr_io import _native
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.pulseq import PulseqSequence, read_pulseq
from spectramr_io.sequence_parts import choice
from spectramr_io.sequence_pathway import pulse_blocks
from spectramr_io.sequence_safety import _MODES, SafeAxis, iec_pns, rf_exposure, safe_pns

__all__ = ["SequenceLimits", "refuse_beyond", "sequence_report"]

#: Seconds of gradients followed at a time, and of them again before the next part: the memory of the models.
_PART_S, _AGAIN_S = 2.0, 0.1
_RASTER_S = 1e-5


@dataclass(frozen=True)
class SequenceLimits:
    """Limits that ``write_sequence(..., limits=)`` and :func:`refuse_beyond` hold a sequence to; None is no limit.

    ``pns_percent`` bounds the estimate of nerve stimulation, by ``iec_pns`` with ``reach_m`` and ``mode``, or with
    ``hardware`` by ``safe_pns``. ``b1rms_ut`` bounds the root mean square of B1+ over the worst ``window_s``, and
    ``b1_ut`` its peak. The defaults are assumptions: a reach of 0.3 m, and the 10 s over which short exposures
    are averaged."""

    pns_percent: float | None = None
    b1rms_ut: float | None = None
    b1_ut: float | None = None
    reach_m: float = 0.3
    mode: str = "normal"
    hardware: Mapping[str, SafeAxis] | None = None
    window_s: float = 10.0

    def __post_init__(self) -> None:
        for name in ("pns_percent", "b1rms_ut", "b1_ut", "reach_m", "window_s"):
            v = getattr(self, name)
            if v is not None and not (math.isfinite(v) and v > 0):
                raise ValueError(f"SequenceLimits: {name} must be positive, got {v}")
        choice("mode", self.mode, _MODES)

    @property
    def record(self) -> dict[str, Any]:
        """The plain values of the option."""
        return asdict(self) | {
            "hardware": self.hardware and {k: asdict(v) for k, v in self.hardware.items()}
        }


def _gradients(seq: PulseqSequence, limits: SequenceLimits, device: Any) -> dict[str, float]:
    import torch

    most = dict.fromkeys(("pns_percent", "grad_mt_m", "slew_t_m_s"), 0.0)
    start, end = 0.0, seq.duration_s
    while start < end:
        length = min(_PART_S, end - start)
        g = torch.from_numpy(seq.gradients(_RASTER_S, start_s=start, duration_s=length)).to(device)
        # A part that begins under a gradient rises to it in one step of its own, before what is kept.
        kept = 0 if start == 0.0 else round(_AGAIN_S / _RASTER_S / 2)
        g = torch.cat([torch.zeros_like(g[:1]), g])
        if g.shape[0] > 2:
            if limits.hardware is None:
                pns = iec_pns(g, _RASTER_S, reach_m=limits.reach_m, mode=limits.mode)["total"]
            else:
                pns = safe_pns(g, _RASTER_S, limits.hardware)["total"]
            slew = g.diff(dim=0).norm(dim=1) / _RASTER_S
            for name, v in (
                ("pns_percent", pns),
                ("grad_mt_m", g.norm(dim=1) * 1e3),
                ("slew_t_m_s", slew),
            ):
                most[name] = max(most[name], float(v[kept:].max()))
        start += _PART_S - _AGAIN_S
    return most


def _pulses(text: str) -> tuple[Any, Any, float]:
    """``(centres in s, energies in uT^2 s, peak in uT)`` of the RF pulses. Pulses of one shape and size are
    sampled once: a long file holds millions of samples and few different pulses."""
    import numpy as np
    import torch

    played = pulse_blocks(text)
    if not played:
        raise ValueError("sequence_report reads the pulses of 1.5 files, and this file holds none")
    kinds: dict[tuple, int] = {}
    of = np.array([kinds.setdefault(tuple(rf[1:5]), len(kinds)) for _, _, rf in played])
    first = [played[int(np.argmax(of == i))][1] for i in range(len(kinds))]
    head, rest = text.split("[BLOCKS]", 1)
    tail = rest[rest.index("\n[") :].split("\n[SIGNATURE]", 1)[0]
    blocks = "\n".join(" ".join([str(i), *row[1:7], "0"]) for i, row in enumerate(first, 1))
    one = _native.sequence_pulses(
        read_pulseq(f"{head}[BLOCKS]\n{blocks}\n{tail}\n".encode()).native
    )
    energy, peak = [], 0.0
    for p in one:
        rf, dt = torch.from_numpy(np.hypot(p["re"], p["im"])), float(p["dt_s"][0])
        energy.append(float(rf_exposure(rf, dt, period_s=1.0 + dt * len(rf))["energy_ut2_s"]))
        peak = max(peak, float(rf.max()) * 1e6 / GAMMA_HZ_PER_T)
    return np.array([t for t, _, _ in played]), np.array(energy)[of], peak


def sequence_report(
    source: str | bytes, limits: SequenceLimits | None = None, *, device: Any = "cpu"
) -> dict[str, Any]:
    """Estimates for the text of a ``.seq`` file of any family: ``duration_s``; ``grad_mt_m`` and ``slew_t_m_s``, the
    largest length of the gradient vector and of its change; ``pns_percent`` of the stimulation limit, with
    ``pns_model``; ``b1_ut``, the peak of B1+; ``b1rms_ut`` over the whole sequence and ``b1rms_window_ut`` over its
    worst ``window_s``, none of it SAR. ``status`` says what they are. The gradients are followed on ``device``.

    **Research estimates; they clear nothing for use on people.**"""
    limits = limits or SequenceLimits()
    data = source.encode() if isinstance(source, str) else source
    sequence = read_pulseq(data)
    times, energies, peak = _pulses(data.decode())
    period, window = max(sequence.duration_s, 1e-9), limits.window_s
    return {
        "status": "research estimate, not a safety check",
        "duration_s": sequence.duration_s,
        **_gradients(sequence, limits, device),
        "pns_model": "iec" if limits.hardware is None else "safe",
        "b1_ut": peak,
        "b1rms_ut": math.sqrt(float(energies.sum()) / period),
        "b1rms_window_ut": math.sqrt(_worst(times, energies, window) / min(window, period)),
    }


def _worst(times: Any, energies: Any, window_s: float) -> float:
    """The largest energy of the pulses that lie within ``window_s`` of each other."""
    import numpy as np

    total = np.concatenate([[0.0], np.cumsum(energies)])
    last = np.searchsorted(times, times + window_s, side="left")
    return float((total[last] - total[:-1]).max(initial=0.0))


def refuse_beyond(
    source: str | bytes, limits: SequenceLimits, *, device: Any = "cpu"
) -> dict[str, Any]:
    """:func:`sequence_report`, or an error that names every limit the sequence is over."""
    report = sequence_report(source, limits, device=device)
    over = [
        f"{name} {report[key]:.3g} over {limit:g}"
        for name, key, limit in (
            ("pns_percent", "pns_percent", limits.pns_percent),
            ("b1rms_ut", "b1rms_window_ut", limits.b1rms_ut),
            ("b1_ut", "b1_ut", limits.b1_ut),
        )
        if limit is not None and report[key] > limit
    ]
    if over:
        raise ValueError(
            f"the sequence is beyond its limits: {', '.join(over)} (research estimates); lower "
            "max_slew_t_m_s, max_grad_mt_m or the flip angles, or lengthen the pulses or tr_ms"
        )
    return report
