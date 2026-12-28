"""Cine of a slice of a patient that breathes and whose heart beats, with the truth of every readout.

A cine reads each line of k-space many times, but the patient passes through few states. So every line is
computed once in each state the scan meets (``scanner_running``), and the k-space of the scan is
gathered from those: a longer scan costs no more. The scan has run for long: its lines are in the steady state,
unless it is asked to start up. As in ``patient_motion`` each line is that of a patient who has always
been in the state of its excitation; :func:`history_error` says what that costs. SIMULATED data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from spectramr_io.cine_errors import history_error, order_error
from spectramr_io.cine_order import ORDERS, measured_phase, played, retrospective_plan, rows_of
from spectramr_io.heart_filling import ASSUMED
from spectramr_io.heart_rhythm import Heartbeat, HeartState, contraction, heart_state
from spectramr_io.patient_motion import Physiology, breathing_state
from spectramr_io.pulseq import PulseqSequence

__all__ = [
    "METHODS", "MODES", "Cine", "acquire_cine", "history_error", "measured_phase", "retrospective_plan",
]  # fmt: skip

MODES = tuple(ORDERS)
#: How the lines are played: each repeated for ever, or all in their order.
METHODS = ("steady", "stepped")
#: How the speed of blood that enters varies over a section.
PROFILES = ("plug",)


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


def _height(maps: Any) -> float:
    """Where the moving organ of ``maps`` is along z, mm."""
    for name in ("lv_centre_mm", "liver_centre_mm"):
        if name in maps.record:
            return float(maps.record[name][2])
    return 0.0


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
    start_up: bool = False,
    method: str = "steady",
    offset_mm: float = 0.0,
    inflow: bool = False,
    inflow_profile: str = "plug",
    wall_history: bool = False,
    batch: int = 64,
    threads: int | None = None,
) -> Cine:
    """A cine of ``frames`` with the Cartesian ``seq`` of one frame.

    ``render`` takes a list of ``(breath, contraction)`` and returns their maps, such as
    ``patient_twin.render_phases``. ``mode``:

    * ``real_time``: no gate. Frame follows frame, each of every ``acceleration``-th line.
    * ``prospective``: after each R wave that the scanner sees and ``gate_ms``, ``views`` lines of each
      frame in turn.
    * ``retrospective``: ``views`` lines over and over until the next R wave the scanner sees, sorted
      afterwards by their share of the measured interval.

    Every line is in the steady state of the sequence, whose dummies then do not matter. With ``start_up`` a
    real-time cine begins right after them, and its first lines are as far from it as their time says.

    ``method`` ``steady`` takes each line as repeated for ever. ``stepped`` plays the lines of a balanced
    sequence pulse by pulse in the order of the scan, one rotation of every cell each: slower, and right where a
    line remembers those before it, which are eddy currents and, below 0.5 T with B0 across the bore,
    concomitant fields. ``still`` is then a scan of whole frames, line after line, of each state.

    ``offset_mm`` is the place of the slice along z from the isocentre, as in ``scanner_twin.play``.

    ``inflow``: blood that enters the slice of a heart with a ``HeartFunction`` is fresh, as the volume of its
    ventricles moves it (``cine_inflow``), in ``kspace`` and ``still`` alike. ``states`` and ``still`` then hold one
    row for each pulse in the middle of a frame, and ``record["inflow_gain"]`` the signal of the blood of the left
    ventricle in each frame over that of blood at rest. ``inflow_profile``: how its speed varies over a section, today
    ``plug`` alone, the same everywhere.

    ``wall_history``: the muscle of such a heart remembers the slice it comes from, as the shortening of the ventricle moves it
    (``chamber_flow.muscle``: the apex is at rest). ``record["wall_gain"]`` is its signal in each frame over that of muscle
    at rest. It overshoots what real scans show (docs/patient-twin.md).

    The heart's ``beats_ms``, ``triggers_s`` and the breathing go by real time. The states are rounded to
    ``physiology.levels``; ``batch`` of them are rendered and played at a time. ``record`` has
    ``through_slice_mm``, the way of the organ through the slice, and ``history_error`` for it."""
    import torch

    from spectramr_io.cine_inflow import Inflow
    from spectramr_io.running_order import play_cine
    from spectramr_io.scanner_closed import noisy
    from spectramr_io.scanner_running import play_running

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
    if mode != "prospective" and heart is not None and heart.gate_ms is not None:
        raise ValueError(f"a {mode} cine has no gate; leave gate_ms out")
    if heart is not None and heart.shots_per_beat != 1:
        raise ValueError(
            "a cine sets the shots of a beat by views and frames; leave shots_per_beat out"
        )
    if method not in METHODS:
        raise ValueError(f"cine method {method!r} is not one of {METHODS}")
    if start_up and method == "stepped":
        raise ValueError("start_up: the stepped method begins in the steady state; leave it out")
    if inflow_profile not in PROFILES:
        raise ValueError(f"inflow_profile {inflow_profile!r} is not one of {PROFILES}")
    if start_up and (inflow or wall_history):
        name = "inflow of blood" if inflow else "wall_history"
        raise ValueError(f"start_up: the {name} is that of a scan that has run for long")
    if start_up and mode != "real_time":
        raise ValueError(f"start_up is for real_time; a {mode} cine waits for the steady state")
    ny, nx = int(matrix[0]), int(matrix[1])
    probe = render([(0.0, 0.0)])[0]
    if getattr(probe, "flow", None) is not None:
        raise ValueError(
            "acquire_cine: flowing blood is not in it; use patient_motion.play_moving for one frame, or "
            "phase_contrast.acquire_phase_contrast for the velocity over the heart phases"
        )
    readout, tr_s, samples = rows_of(seq, ny, float(probe.fov_mm[0]))
    if samples != nx:
        raise ValueError(f"the sequence reads {samples} samples a line, the matrix has {nx}")
    given = (acceleration,) if mode == "real_time" else (views, heart)
    frame, row, time = ORDERS[mode](ny, frames, tr_s, *given)

    clock = None if heart is None else Heartbeat(
        heart.rr_ms, heart.start, beats_ms=heart.beats_ms, before=heart.before,
        strengths=heart.strengths, kicks=heart.kicks, filling=heart.filling,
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
    share = None
    if mode == "real_time":
        frame_time = np.asarray([time[frame == f].mean() for f in range(frames)])
        true = states_at(frame_time)[0]
    else:
        share = (np.arange(frames) + 0.5) / frames
        if mode == "prospective":
            share = (heart.gate_ms + share * frames * views * tr_s * 1e3) / heart.rr_ms
        frame_time = share * heart.rr_ms * 1e-3
        true = physiology.rounded(
            np.stack([np.zeros(frames), contraction(share, heart.filling)], 1)
        )
    states, of = np.unique(np.concatenate([at, true]), axis=0, return_inverse=True)
    of = of.reshape(-1)
    truth, enter = of[len(time) :], None
    if inflow or wall_history:
        enter = Inflow(
            seq, scanner, render, physiology, clock, matrix=(ny, nx), tr_s=tr_s, offset_mm=offset_mm,
            times_s=time, frames_s=frame_time, share=share, states=states, of=of, threads=threads,
            gate_s=heart.gate_ms * 1e-3 if mode == "prospective" else 0.0,
            blood=inflow, wall=wall_history,
        )  # fmt: skip
        render = enter.render
    place = {"offset_mm": offset_mm, "threads": threads}
    maps, parts, ordered, std, first, flat = [], [], [], 0.0, None, True
    if method == "stepped":
        again = (ny, views, heart) if mode == "retrospective" else None
        rows, pulse = played(mode, readout[row], time, tr_s, again)
        rows = rows if again is None else readout[rows]
    for i in range(0, len(states), batch):
        some = render([(float(b), float(c)) for b, c in states[i : i + batch]])
        maps += list(some)
        if method == "steady":
            steady = play_running(seq, some, scanner, matrix=(ny, nx), **place)
            std, flat = steady.noise_std, steady.balanced
            parts.append(steady.signal)
            continue
        mine = np.flatnonzero((of[: len(time)] >= i) & (of[: len(time)] < i + batch))
        blood = None if enter is None else enter.stepped(i, len(some), mine)
        whole, got, std = play_cine(
            seq, some, scanner, (ny, nx), rows, pulse[mine], of[mine] - i, blood=blood, **place
        )
        parts.append(whole)
        ordered.append((mine, got))
    on = lambda v: torch.from_numpy(np.asarray(v)).to(parts[0].device)  # noqa: E731
    still = torch.cat(parts)[:, :, on(readout)]
    if ordered:
        lines = still.new_empty((len(time), still.shape[1], nx))  # (readout, coil, nx)
        for mine, got in ordered:
            lines[on(mine)] = got
    else:
        lines = still[on(of[: len(time)]), :, on(row)]
        if enter is not None:
            alone = lambda some, gains: play_running(  # noqa: E731
                seq, some, scanner, matrix=(ny, nx), gains=gains, **place
            ).signal[..., on(readout), :]
            still, lines = enter.steady(still, lines, row, alone, batch)
    if start_up:
        start = (of[: len(time)], readout[row])
        first = play_running(seq, maps, scanner, matrix=(ny, nx), start=start, **place).first
        lines[: len(first)] = first
    if noise_seed is not None:
        # A readout that several frames take has one noise.
        _, one, back = np.unique(time, return_index=True, return_inverse=True)
        apart = lines[on(one)].permute(1, 0, 2).flatten(1).contiguous()
        apart = noisy(apart, std, noise_seed, threads).unflatten(1, (-1, nx)).permute(1, 0, 2)
        lines = apart[on(back.reshape(-1))]
    kspace = lines.new_zeros((frames, *still.shape[1:]))
    kspace[on(frame), :, on(row)] = lines

    def table(values: Any, empty: Any) -> np.ndarray:
        out = np.full((frames, ny), empty, dtype=np.asarray(values).dtype)
        out[frame, row] = values
        return out

    met = [_height(maps[i]) for i in np.unique(of[: len(time)])]
    through = max(met) - min(met)
    off, case = 0.0, "the lines are played in their order"
    if method == "steady":
        by = None if mode == "real_time" else views
        off, case = order_error(scanner, flat, ny, tr_s, acceleration, by, offset_mm)
    many, gain, wall_gain = len(states), None, None
    if enter is not None:
        gain, wall_gain = enter.mean("left"), enter.mean("wall")
        truth, kept = enter.truth, enter.rows[:, 0]
        states, maps = states[kept], [maps[k] for k in kept]
    record = {
        "mode": mode, "method": method, "offset_mm": float(offset_mm),
        "inflow": inflow_profile if inflow else None, "inflow_gain": gain,
        "wall_history": wall_history, "wall_gain": wall_gain,
        "filling": None if heart is None else {**asdict(heart.filling), "assumed": ASSUMED},
        "settling_lines": 0 if first is None else len(first),
        "through_slice_mm": through, "history_error": history_error(through, flat),
        "order_error": off, "order_case": case,
        "tr_ms": tr_s * 1e3, "states": many, "levels": physiology.levels,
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
        frame_time_s=frame_time, truth=truth, states=states, still=still, maps=maps,
        record=record,
    )  # fmt: skip
