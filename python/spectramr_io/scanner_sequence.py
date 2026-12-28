"""What the closed form of ``scanner_closed`` takes from a ``.seq`` file: the repetitions, the lines
and their timing, the steady-state echo amplitude of a cell, and every refusal by name."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io._kept import Kept
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.sequence_read import read_periods
from spectramr_io.tissue_maps import decay_exponent

__all__ = ["echo_amplitude", "kept_lines", "read_cartesian", "refuse", "refuse_unsteady", "steady_mz"]

#: Fewest turns across a voxel of the slice axis that the net moment of a repetition must make.
MIN_TURNS = 1.5
#: Largest relative distance of the first acquired line from the steady state.
MAX_TRANSIENT = 1e-3
#: Largest share ``exp(-TR/T2)`` of the transverse magnetisation that may reach the next
#: excitation. At this share the closed form is within 3e-3 of the engine; a 10 ms gradient echo,
#: at 0.6 to 0.95, is off by up to 0.8 even with RF spoiling.
MAX_SURVIVAL = 0.1
#: Largest spread of the b value over the lines, s/mm^2.
MAX_B_SPREAD = 5.0
_READ = Kept(4)


def refuse(what: str) -> ValueError:
    return ValueError(f"closed form: {what}; use play() or play_volume()")


def _same(values: Sequence[float], tol: float = 1e-9) -> bool:
    return max(values) - min(values) <= tol * max(1.0, abs(values[0]))


def read_cartesian(seq: PulseqSequence, field_t: float, voxel_mm: float) -> dict:
    """The acquisition of ``seq`` as the closed form needs it, or a refusal by name."""
    key = (float(field_t), float(voxel_mm))
    kept = _READ.of(seq.native, key, lambda: _read_cartesian(seq, field_t, voxel_mm))
    return {k: v.copy() if hasattr(v, "copy") else v for k, v in kept.items()}


def _read_cartesian(seq: PulseqSequence, field_t: float, voxel_mm: float) -> dict:
    import numpy as np

    roles, periods, readouts = read_periods(seq, field_t)
    reps: list[dict] = []
    for i, (excitation, refocusing) in enumerate(roles):
        if excitation:
            reps.append({"exc": i, "ref": None, "read": []})
        elif refocusing and reps:
            if reps[-1]["ref"] is not None:
                raise refuse("an echo train (several refocusing pulses) is not served")
            reps[-1]["ref"] = i
        else:
            raise refuse("an inversion or preparation pulse is not served")
    of_pulse = {rep[name]: rep for rep in reps for name in ("exc", "ref")}
    for r, readout in enumerate(readouts):
        if rep := of_pulse.get(readout["period"]):
            rep["read"].append(r)
    taken = [rep for rep in reps if rep["read"]]
    if not taken:
        raise refuse("the sequence has no ADC")
    spin_echo = taken[0]["ref"] is not None
    if any((rep["ref"] is not None) != spin_echo for rep in reps):
        raise refuse("spin and gradient echoes are mixed")
    if any(len(rep["read"]) > 1 for rep in taken):
        raise refuse("more than one readout per excitation (as in EPI) is not served")
    if spin_echo and any(readouts[rep["read"][0]]["period"] != rep["ref"] for rep in taken):
        raise refuse("a readout before the refocusing pulse is not served")

    q = np.array([p["q"] for p in periods])
    least = MIN_TURNS / (voxel_mm * 1e-3)
    total = q[[rep["exc"] for rep in reps[:-1]]].reshape(-1, 3)
    if spin_echo:
        if (np.linalg.norm(total, axis=1) < least).any():
            raise refuse("the crusher moment is too small")
        total = q[[rep["ref"] for rep in reps[:-1]]].reshape(-1, 3) - total
    if (np.linalg.norm(total, axis=1) < least).any():
        raise refuse("the transverse magnetisation is not spoiled (balanced sequence)")

    flip = [periods[rep["exc"]]["flip_deg"] for rep in reps]
    half = [periods[rep["exc"]]["dt_s"] for rep in reps]
    tr = [periods[rep["exc"]]["dt_s"] + (periods[rep["ref"]]["dt_s"] if spin_echo else 0.0)
          for rep in reps]  # fmt: skip
    ref = [periods[rep["ref"]]["flip_deg"] for rep in reps] if spin_echo else [180.0]
    # The last repetition ends with the file, not with the next excitation.
    if not (_same(flip) and _same(ref) and _same(tr[:-1] or tr) and (not spin_echo or _same(half))):
        raise refuse("the flip angle, TE or TR varies between repetitions")
    events = seq.timeline()
    order = [rep["read"][0] for rep in taken]
    first = readouts[order[0]]
    t_s = np.asarray(first["t_s"])
    times = [readouts[r]["t_s"] for r in order]
    if any(len(t) != len(t_s) for t in times) or not np.allclose(times, t_s, rtol=0.0, atol=1e-10):
        raise refuse("the readouts differ in sample count or timing")
    played = np.stack([readouts[r]["q"] for r in order])
    k = played - (q[[rep["exc"] for rep in taken]][:, None] if spin_echo else 0.0)
    if np.ptp(k[..., 1:], axis=1).max() > 1e-3:
        raise refuse("ky or kz changes during a readout (not Cartesian)")
    phases = []
    for rep, r in zip(taken, order, strict=True):
        exc = periods[rep["exc"]]["phase_rad"]
        rx = readouts[r]["phase_rad"]
        if spin_echo:
            turn = 2.0 * periods[rep["ref"]]["phase_rad"] - exc - rx + math.pi
        else:
            turn = exc - rx
        phases.append(turn)
    if np.ptp(k[..., 0], axis=0).max() > 1e-3:
        raise refuse("the readouts differ in kx (a reversed or non-Cartesian readout)")
    b = np.array([events[r].b for r in order])
    if np.ptp(b) > MAX_B_SPREAD:
        raise refuse("the diffusion weighting varies between lines")
    centre = int(np.abs(k[:, len(t_s) // 2, 1:]).sum(axis=1).argmin())
    exc_time = half[0] if spin_echo else 0.0
    since = t_s + exc_time
    return {
        "spin_echo": spin_echo,
        "flip": flip[0],
        "refocus": ref[0],
        "tau": half[0],
        "tr": tr[0],
        # Time since the excitation, and the net dephasing time of each sample.
        "t": since,
        "dephasing": since - 2.0 * half[0] if spin_echo else since,
        "kx": k[0, :, 0],
        "ky": k[:, 0, 1],
        "kz": k[:, 0, 2],
        "k": played.reshape(-1, 3),
        "t_s": np.concatenate(times),
        "dwell": float(first["dwell_s"]),
        "phase": np.asarray(phases),
        "first": next(i for i, rep in enumerate(reps) if rep["read"]),
        "b": float(b[centre]),
        "b_tensor": events[order[centre]].b_tensor,
        # Of each line, its readout of the sequence and its excitation.
        "readouts": np.asarray(order),
        "excitations": np.asarray([i for i, rep in enumerate(reps) if rep["read"]]),
        "events": events,
        "reference": order[centre],
    }


def steady_mz(a: dict, t1_s: Any, angle: Any, turn: Any) -> tuple[Any, Any]:
    """``(Mz before the excitation, its gain per repetition)``; ``turn`` is the cosine of the
    refocusing angle of a spin echo and unused otherwise."""
    import torch

    if a["spin_echo"]:
        ea = torch.exp(-a["tau"] / t1_s)
        eb = torch.exp(-(a["tr"] - a["tau"]) / t1_s)
        g = torch.cos(angle) * turn * ea * eb
        h = 1.0 + eb * (turn * (1.0 - ea) - 1.0)
    else:
        e1 = torch.exp(-a["tr"] / t1_s)
        g = torch.cos(angle) * e1
        h = 1.0 - e1
    return h / (1.0 - g), g


def echo_amplitude(
    a: dict, maps: Any, b1: Any, scale: Any, adc_known: bool, ideal_spoiling: bool, checks: list
) -> Any:
    """The echo amplitude of every cell of one layer, ``(h, w)`` float32, steady state. What may
    refuse it goes to ``checks``, which ``refuse_unsteady`` reads from the device once per scan."""
    import torch

    t1 = maps.t1_ms.double() * 1e-3
    occupied = maps.pd > 0
    broken = (occupied & ~((maps.t1_ms > 0) & (maps.t2_ms > 0))).any()
    t1 = torch.where(occupied, t1, torch.ones_like(t1))
    angle = torch.deg2rad(a["flip"] * b1.double() * scale[0])
    turn = None
    if a["spin_echo"]:
        turn = torch.cos(torch.deg2rad(a["refocus"] * b1.double() * scale[1]))
    mz, g = steady_mz(a, t1, angle, turn)
    away = (1.0 - mz).abs() * g.abs() ** a["first"] / mz.abs().clamp_min(1e-12)
    away = torch.where(occupied, away, torch.zeros_like(away)).max()
    left = torch.zeros_like(away)
    if not ideal_spoiling:
        t2 = torch.where(occupied, maps.t2_ms.double() * 1e-3, torch.ones_like(t1))
        rest = a["tr"] - (a["tau"] if a["spin_echo"] else 0.0)
        left = torch.where(occupied, torch.exp(-rest / t2), 0.0).max()
    checks.append(torch.stack([broken.double(), away, left]))
    s = maps.pd.double() * mz * torch.sin(angle)
    if a["spin_echo"]:
        s = s * 0.5 * (1.0 - turn)
    if adc_known and a["b"] > 0:
        s = s * torch.exp(-decay_exponent(maps, a["b"], a["b_tensor"]))
    return torch.where(occupied, s, torch.zeros_like(s)).float()


def refuse_unsteady(checks: list) -> None:
    """Raises on what ``echo_amplitude`` found that the steady state does not serve."""
    import torch

    broken, away, left = torch.stack(checks).amax(0).tolist()
    if broken:
        raise ValueError("closed form: a cell has pd > 0 but t1_ms or t2_ms <= 0")
    if not away <= MAX_TRANSIENT:
        raise refuse(
            f"the first line is {away:.1e} from the steady state (at most "
            f"{MAX_TRANSIENT:.0e}): the transient is not served, add dummy repetitions"
        )
    if left > MAX_SURVIVAL:
        raise refuse(
            f"{left:.2f} of the transverse magnetisation survives to the next excitation (at "
            f"most {MAX_SURVIVAL}); a sequence read with ideal_spoiling=True (read_pulseq) takes the signal as "
            "if none did"
        )


def kept_lines(a: dict, lines: Sequence[int] | None) -> dict:
    """What ``read_cartesian`` found, of the readouts ``lines`` (in play order) alone."""
    import numpy as np

    if lines is None:
        return a
    pick, count, nx = np.asarray(lines, dtype=np.int64), len(a["ky"]), len(a["kx"])
    if pick.ndim != 1 or not pick.size or pick.min() < 0 or pick.max() >= count:
        raise ValueError(f"scan_volume: lines must be indices of the {count} readouts")
    per_line = ("ky", "kz", "phase", "readouts", "excitations", "echo", "shot")
    out = {**a, **{n: a[n][pick] for n in per_line if n in a}}
    for name in ("k", "t_s"):
        rows = a[name].reshape(count, nx, *a[name].shape[1:])[pick]
        out[name] = rows.reshape(-1, *a[name].shape[1:])
    return out
