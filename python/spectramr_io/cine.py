"""Cine of a slice of a patient that breathes and whose heart beats, with the truth of every readout.

A cine reads each line of k-space many times, but the patient passes through few states. So the sequence of
ONE frame is played once in every state the scan meets, together (``scanner_states``), and the k-space of the
scan is gathered from those: a longer scan costs no more plays. As in ``patient_motion`` each line is that of
a patient who has always been in the state of its excitation. SIMULATED data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io.heart_rhythm import (
    Heartbeat,
    HeartState,
    contraction,
    heart_state,
    real_times,
    true_waves,
)
from spectramr_io.patient_motion import Physiology, breathing_state
from spectramr_io.pulseq import PulseqSequence

__all__ = ["MODES", "Cine", "acquire_cine", "measured_phase"]

#: How the lines of a cine are ordered in time.
MODES = ("real_time", "prospective", "retrospective")


@dataclass(frozen=True)
class Cine:
    """``kspace`` ``(frame, coil, ny, nx)`` complex64, centred, 0 where ``sampling`` ``(frame, ny)`` is
    false; ``noise_std`` is the noise of a sample.

    Of every line the arrays ``(frame, ny)`` say what it saw, NaN or -1 where none was read: ``time_s``
    since the first readout, waits included, ``beat``, ``cycle`` (the share of a regular beat),
    ``contraction`` and ``breath``.

    ``truth`` is the index of each frame's true state in ``states`` ``(state, 2)`` ``(breath,
    contraction)``, whose noise-free k-space with every line ``still`` ``(state, coil, ny, nx)`` holds, and
    whose maps ``maps`` lists. A frame of a real-time cine is true at ``frame_time_s``, the middle of its
    readouts; one of a gated cine at the middle of its share of a regular beat, breath out."""

    kspace: Any
    sampling: np.ndarray
    noise_std: float
    time_s: np.ndarray
    beat: np.ndarray
    cycle: np.ndarray
    contraction: np.ndarray
    breath: np.ndarray
    frame_time_s: np.ndarray
    truth: np.ndarray
    states: np.ndarray
    still: Any
    maps: Sequence[Any]
    simulated: bool = True
    record: dict = field(default_factory=dict)

    def true_kspace(self) -> Any:
        """``(frame, coil, ny, nx)``: every frame's true state, all lines, no noise."""
        import torch

        return self.still[torch.from_numpy(self.truth).to(self.still.device)]


def _rows(seq: PulseqSequence, ny: int, fov_y_mm: float) -> tuple[np.ndarray, float, int]:
    """The readout that reads each row of one frame, the repetition time and the samples of a line."""
    events = seq.timeline()
    row = [round(float(e.k[len(e.k) // 2][1]) * fov_y_mm * 1e-3) + ny // 2 for e in events]
    if sorted(row) != list(range(ny)):
        raise ValueError(f"a cine needs a sequence that reads each of the {ny} lines once")
    times = [e.t_excitation_s for e in events]
    if len(set(times)) != len(times):
        raise ValueError("a cine needs an excitation for each line; an echo train has fewer")
    if len({len(e.k) for e in events}) != 1:
        raise ValueError("a cine needs readouts of one length")
    return np.argsort(row), float(events[0].tr_s), len(events[0].k)


def _real_time(ny: int, frames: int, tr_s: float, acceleration: int) -> tuple[np.ndarray, ...]:
    """``(frame, row, time)`` of every readout: frame after frame, each a comb of every
    ``acceleration``-th line that moves by one from frame to frame."""
    at = [(f, r) for f in range(frames) for r in range(f % acceleration, ny, acceleration)]
    frame, row = np.asarray(at).T
    return frame, row, np.arange(len(at)) * tr_s


def _segments(ny: int, views: int) -> list[np.ndarray]:
    """Lines read in one beat: every ``n``-th of k-space, so that each segment spans it."""
    count = -(-ny // views)
    return [np.arange(i, ny, count) for i in range(count)]


def _waves(h: Heartbeat, until_s: float) -> np.ndarray:
    """The R waves that the scanner sees."""
    waves = true_waves(h, until_s) if h.triggers_s is None else np.asarray(h.triggers_s)
    return waves[waves >= 0]


def _prospective(
    ny: int, frames: int, tr_s: float, views: int, h: Heartbeat
) -> tuple[np.ndarray, ...]:
    """After each wave, and the delay ``gate_ms``, one segment of every frame in turn."""
    if h.gate_ms is None:
        raise ValueError("a prospective cine needs a heartbeat with gate_ms, 0 for none")
    segments = _segments(ny, views)
    span = frames * views * tr_s + h.gate_ms * 1e-3
    if span > h.rr_ms * 1e-3:
        raise ValueError(
            f"{frames} frames of {views} lines take {1e3 * span:.0f} ms of a beat of {h.rr_ms} ms"
        )
    shots = frames * views
    # Waits are part of this scan in a regular rhythm too, so its waves are listed.
    if h.regular and h.triggers_s is None:
        waves = true_waves(h, 2.0 * (len(segments) + 1) * (span + h.rr_ms * 1e-3))
        h = replace(h, triggers_s=tuple(waves.tolist()))
    slots = np.arange(len(segments) * shots) * tr_s
    times = real_times(slots, replace(h, shots_per_beat=shots), tr_s).reshape(-1, frames, views)
    at = [
        (f, row, times[s, f, v])
        for s, rows in enumerate(segments) for f in range(frames) for v, row in enumerate(rows)
    ]  # fmt: skip
    frame, row, time = (np.asarray(v) for v in zip(*at, strict=True))
    return frame, row, time


def measured_phase(times_s: Any, waves_s: Any) -> tuple[np.ndarray, np.ndarray]:
    """What a retrospective reconstruction makes of the times: the number of the detected wave before
    each, and the share of the time to the next one. -1 and NaN before the first and after the last."""
    times, waves = np.asarray(times_s, np.float64), np.asarray(waves_s, np.float64)
    if len(waves) < 2:
        raise ValueError("retrospective gating needs two R waves")
    i = np.searchsorted(waves, times, side="right") - 1
    inside = (i >= 0) & (i < len(waves) - 1)
    j = np.where(inside, i, 0)
    share = np.where(inside, (times - waves[j]) / (waves[j + 1] - waves[j]), np.nan)
    return np.where(inside, i, -1), share


def _retrospective(
    ny: int, frames: int, tr_s: float, views: int, h: Heartbeat
) -> tuple[np.ndarray, ...]:
    """The scan runs on: between two detected waves one segment is read over and over, and the next one
    after. Each line of a frame is the readout nearest to it in measured phase."""
    segments = _segments(ny, views)
    length = 2.0 * (len(segments) + 2) * h.rr_ms * 1e-3
    waves = _waves(h, length)
    if len(waves) < len(segments) + 1:
        raise ValueError(
            f"{len(waves)} R waves for the {len(segments)} segments of a retrospective cine; give more"
        )
    times = np.arange(int(np.ceil(waves[len(segments)] / tr_s)) + 1) * tr_s
    wave, share = measured_phase(times, waves[: len(segments) + 1])
    out = []
    for s, rows in enumerate(segments):
        mine = np.flatnonzero(wave == s)
        for v, row in enumerate(rows):
            read = mine[v :: len(rows)]
            if not len(read):
                raise ValueError(f"beat {s} is too short for {len(rows)} lines; use fewer views")
            for f in range(frames):
                off = np.abs(share[read] - (f + 0.5) / frames)
                out.append((f, row, times[read[np.minimum(off, 1 - off).argmin()]]))
    frame, row, time = (np.asarray(v) for v in zip(*out, strict=True))
    return frame, row, time


def acquire_cine(
    seq: PulseqSequence,
    render: Callable[[list[tuple[float, float]]], Sequence[Any]],
    scanner: Any,
    physiology: Physiology,
    *,
    frames: int,
    matrix: tuple[int, int],
    noise_seed: int | None,
    mode: str = "real_time",
    acceleration: int = 1,
    views: int = 8,
    method: str = "tissues",
    batch: int = 64,
    threads: int | None = None,
) -> Cine:
    """A cine of ``frames`` with the Cartesian ``seq`` of one frame, its dummies ahead of the scan.

    ``render`` takes a list of ``(breath, contraction)`` and returns their maps, such as
    ``patient_twin.render_phases``. ``mode``:

    * ``real_time``: no gate. Frame follows frame, each of every ``acceleration``-th line.
    * ``prospective``: after each R wave that the scanner sees and ``gate_ms``, ``views`` lines of each
      frame in turn.
    * ``retrospective``: ``views`` lines over and over until the next R wave the scanner sees, sorted
      afterwards by their share of the measured interval.

    The heart's ``beats_ms``, ``triggers_s`` and the breathing go by real time. The states are rounded to
    ``physiology.levels``. ``method`` is that of ``play_states``, which gets ``batch`` states at a time."""
    import torch

    from spectramr_io.scanner_closed import noisy
    from spectramr_io.scanner_states import play_states

    if mode not in MODES:
        raise ValueError(f"cine mode {mode!r} is not one of {MODES}")
    for name, v in (("frames", frames), ("acceleration", acceleration), ("views", views),
                    ("batch", batch)):  # fmt: skip
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive int, got {v!r}")
    if mode != "real_time" and acceleration != 1:
        raise ValueError(f"a {mode} cine reads every line; acceleration is for real_time")
    if scanner.digitiser is not None:
        raise ValueError("acquire_cine: a converter is not in it; digitise the k-space it returns")
    if scanner.errors is not None and "motion" in scanner.errors.beyond_scan():
        raise ValueError("acquire_cine: the scanner's motion is that of one frame; leave it out")
    heart = physiology.heartbeat
    if heart is None and mode != "real_time":
        raise ValueError(f"a {mode} cine needs a heartbeat")
    if mode == "real_time" and heart is not None and heart.gate_ms is not None:
        raise ValueError("a real_time cine has no gate; leave gate_ms out")
    ny, nx = int(matrix[0]), int(matrix[1])
    order = {"real_time": _real_time, "prospective": _prospective, "retrospective": _retrospective}
    probe = render([(0.0, 0.0)])[0]
    if getattr(probe, "flow", None) is not None:
        raise ValueError(
            "acquire_cine: flowing blood is not in it; use patient_motion.play_moving for one frame, or "
            "phase_contrast.acquire_phase_contrast for the velocity over the heart phases"
        )
    readout, tr_s, samples = _rows(seq, ny, float(probe.fov_mm[0]))
    if samples != nx:
        raise ValueError(f"the sequence reads {samples} samples a line, the matrix has {nx}")
    given = (acceleration,) if mode == "real_time" else (views, heart)
    frame, row, time = order[mode](ny, frames, tr_s, *given)

    clock = None if heart is None else Heartbeat(
        heart.rr_ms, heart.start, beats_ms=heart.beats_ms, before=heart.before,
        strengths=heart.strengths,
    )  # fmt: skip

    def states_at(times: Any) -> tuple[Any, HeartState]:
        """``(time, 2)`` rounded states, and the heart."""
        times = np.asarray(times, np.float64)
        still = HeartState(np.zeros(len(times)), np.zeros(len(times)),
                           np.zeros(len(times), np.int64), np.ones(len(times)))  # fmt: skip
        now = still if clock is None else heart_state(times, clock, tr_s)
        breath = breathing_state(times, physiology.breathing)
        return physiology.rounded(np.stack([breath, now.contraction], 1)), now

    at, heart_then = states_at(time)
    if mode == "real_time":
        frame_time = np.asarray([time[frame == f].mean() for f in range(frames)])
        true = states_at(frame_time)[0]
    else:
        share = (np.arange(frames) + 0.5) / frames
        if mode == "prospective":
            share = (heart.gate_ms + share * frames * views * tr_s * 1e3) / heart.rr_ms
        frame_time = share * heart.rr_ms * 1e-3
        true = physiology.rounded(np.stack([np.zeros(frames), contraction(share)], 1))
    states, of = np.unique(np.concatenate([at, true]), axis=0, return_inverse=True)
    of = of.reshape(-1)
    maps, parts, std = [], [], 0.0
    for i in range(0, len(states), batch):
        some = render([(float(b), float(c)) for b, c in states[i : i + batch]])
        played = play_states(seq, some, scanner, matrix=(ny, nx), method=method, threads=threads)
        std = float(played.noise_std[0])
        maps += list(some)
        parts.append(played.signal.unflatten(-1, (ny, nx)))
    on = lambda v: torch.from_numpy(np.asarray(v)).to(parts[0].device)  # noqa: E731
    still = torch.cat(parts)[:, :, on(readout)]
    lines = still[on(of[: len(time)]), :, on(row)]  # (readout, coil, nx)
    if noise_seed is not None:
        flat = noisy(lines.permute(1, 0, 2).flatten(1).contiguous(), std, noise_seed, threads)
        lines = flat.unflatten(1, (-1, nx)).permute(1, 0, 2)
    kspace = lines.new_zeros((frames, *still.shape[1:]))
    kspace[on(frame), :, on(row)] = lines

    def table(values: Any, empty: Any) -> np.ndarray:
        out = np.full((frames, ny), empty, dtype=np.asarray(values).dtype)
        out[frame, row] = values
        return out

    record = {
        "mode": mode, "tr_ms": tr_s * 1e3, "states": len(states), "levels": physiology.levels,
        "acceleration": acceleration, "views": None if mode == "real_time" else views,
        "scan_s": float(time.max() + tr_s),
        "beats": len(np.unique(heart_then.beat)) if heart is not None else 0,
    }  # fmt: skip
    return Cine(
        kspace=kspace, sampling=table(np.ones(len(time), bool), False), noise_std=std,
        time_s=table(time, np.nan), beat=table(heart_then.beat, -1),
        cycle=table(heart_then.cycle % 1.0, np.nan),
        contraction=table(heart_then.contraction, np.nan),
        breath=table(breathing_state(time, physiology.breathing), np.nan),
        frame_time_s=frame_time, truth=of[len(time) :], states=states, still=still, maps=maps,
        record=record,
    )  # fmt: skip
