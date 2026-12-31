"""The closed form of a CPMG fast spin echo, for ``scanner_closed.scan_volume``: the echoes of
every cell from an extended phase graph, with stimulated echoes, at the steady state of the
repetition. Each ``(ky, kz)`` line takes the amplitude of the echo that read it.

This is not the graph of ``kernels/epg.rs`` (nor of the parity owner it ports): that one takes one
refocusing angle, starts from equilibrium, returns the echoes only, on the CPU, and has no Python
binding. A steady state also needs the longitudinal magnetisation left at the end of the train, one
angle per echo and the device of the maps, so the graph is written here, with the same conventions.

The graph keeps the pathways a crushed, balanced train refocuses. Longitudinal orders above zero
and transverse magnetisation left by one repetition are dropped. ``play`` computes the same echoes
from the file's gradients and is the reference. The result is SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from spectramr_io import _native
from spectramr_io._kept import Kept
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_sequence import MAX_B_SPREAD, MAX_SURVIVAL, MAX_TRANSIENT, refuse
from spectramr_io.tissue_maps import refuse_tensor

__all__ = [
    "echo_amplitudes",
    "is_echo_train",
    "read_echo_train",
    "steady_train",
]

#: Largest moment, cycles/m, by which an echo period may miss twice the excitation's.
_BALANCE = 1e-3
#: What depends on the sequence alone: the scans of one protocol read it once.
_IS_TRAIN, _READ = Kept(8), Kept(4)


def is_echo_train(seq: PulseqSequence) -> bool:
    """Whether some excitation is followed by more than one refocusing pulse."""
    return _IS_TRAIN.of(seq.native, None, lambda: _is_echo_train(seq))


def _is_echo_train(seq: PulseqSequence) -> bool:
    count = 0
    for excitation, refocusing in _native.sequence_pulse_roles(seq.native):
        count = 0 if excitation else count + refocusing
        if count > 1:
            return True
    return False


def read_echo_train(seq: PulseqSequence, field_t: float, voxel_mm: float) -> dict:
    """The acquisition of ``seq`` with the keys of ``read_cartesian`` that the readout sum uses,
    and ``echo``, the echo of every line."""
    key = (float(field_t), float(voxel_mm))
    kept = _READ.of(seq.native, key, lambda: _read_echo_train(seq, field_t, voxel_mm))
    return {k: v.copy() if hasattr(v, "copy") else v for k, v in kept.items()}


def _read_echo_train(seq: PulseqSequence, field_t: float, voxel_mm: float) -> dict:
    import numpy as np

    pulses = _native.sequence_pulses(seq.native)
    periods, readouts = _native.sequence_periods(seq.native, float(field_t))
    shots: list[dict] = []
    inversion = None
    for i, p in enumerate(pulses):
        if p["excitation"]:
            shots.append({"inv": inversion, "exc": i, "ref": [], "back": None})
            inversion = None
        elif not p["refocusing"]:
            if _at_echo(shots, periods, i):
                shots[-1]["back"] = i
            else:
                inversion = i
        elif shots:
            shots[-1]["ref"].append(i)
        else:
            raise refuse("a refocusing pulse before the first excitation")
    of_period = {r["period"]: n for n, r in enumerate(readouts)}
    for s in shots:
        s["read"] = [of_period[i] for i in s["ref"] if i in of_period]
    taken = [s for s in shots if s["read"]]
    if len(of_period) != len(readouts) or sum(len(s["read"]) for s in taken) != len(readouts):
        raise refuse("every readout of an echo train must follow its own refocusing pulse")
    count, restored = len(shots[0]["ref"]), shots[0]["back"] is not None
    etl = count - restored
    if any(len(s["ref"]) != count or (s["back"] is None) == restored for s in shots) or any(
        len(s["read"]) != etl for s in taken
    ):
        raise refuse("the trains differ in length or are read in part")

    def of(i: int, key: str) -> Any:
        return periods[i][key]

    def timing(s: dict) -> tuple[list[float], float]:
        inv, parts = s["inv"], [s["exc"], *s["ref"], *([s["back"]] if restored else [])]
        before = [0.0, 0.0] if inv is None else [of(inv, "dt_s"), of(inv, "flip_deg")]
        # The last repetition ends with the file, not with the next excitation.
        row = [*before, *(of(i, "flip_deg") for i in parts), *(of(i, "dt_s") for i in parts[:-1])]
        return row, before[0] + sum(of(i, "dt_s") for i in parts)

    rows, lengths = zip(*(timing(s) for s in shots), strict=True)
    if not (np.allclose(rows, rows[0]) and np.allclose(lengths[:-1] or lengths, lengths[0])):
        raise refuse("the flip angles, TI, echo spacing or TR vary between repetitions")
    ti, inversion_deg = rows[0][:2]
    tau = of(shots[0]["exc"], "dt_s")
    esp = 2.0 * tau
    if not np.allclose([of(i, "dt_s") for i in shots[0]["ref"][:-1]], esp):
        raise refuse("the echo spacing is not twice the time to the first refocusing pulse")
    refocus_phase = of(shots[0]["ref"][0], "phase_rad")
    for s in shots:
        q = np.asarray(of(s["exc"], "q"))
        if np.linalg.norm(q) * 2.0 < 1.5 / (voxel_mm * 1e-3):
            raise refuse("the crusher moment is too small")
        for i in s["ref"][:-1]:
            if np.abs(np.asarray(of(i, "q")) - 2.0 * q).max() > _BALANCE:
                raise refuse("an echo train whose encoding is not rewound between its echoes")
        turns = [of(i, "phase_rad") - of(s["exc"], "phase_rad") for i in s["ref"]]
        same = [of(i, "phase_rad") - refocus_phase for i in s["ref"]]
        if np.abs(np.cos(turns)).max() > 1e-6 or np.abs(np.sin(np.divide(same, 2))).max() > 1e-6:
            raise refuse("the train is not CPMG")
        if restored:
            turn = of(s["back"], "phase_rad") - of(s["exc"], "phase_rad")
            if (
                np.abs(np.asarray(of(s["ref"][-1], "q")) - q).max() > _BALANCE
                or math.cos(turn) > -1 + 1e-9
            ):
                raise refuse("the pulse at the last echo does not turn it back to z")

    order = [r for s in taken for r in s["read"]]
    t_s = np.asarray(readouts[order[0]]["t_s"])
    lines, phases = [], []
    counted = np.cumsum([p["excitation"] for p in pulses]) - 1
    for s in taken:
        q, exc = np.asarray(of(s["exc"], "q")), of(s["exc"], "phase_rad")
        for r in s["read"]:
            readout = readouts[r]
            k = np.asarray(readout["q"]) - q
            if len(k) != len(t_s) or not np.allclose(readout["t_s"], t_s, rtol=0.0, atol=1e-10):
                raise refuse("the readouts differ in sample count or timing")
            if np.ptp(k[:, 1:], axis=0).max() > 1e-3:
                raise refuse("ky or kz changes during a readout (not Cartesian)")
            lines.append(k)
            phases.append(2.0 * refocus_phase - exc - readout["phase_rad"] + math.pi)
    k = np.stack(lines)
    if np.ptp(k[..., 0], axis=0).max() > 1e-3:
        raise refuse("the readouts differ in kx (a reversed or non-Cartesian readout)")
    echo = np.tile(np.arange(etl), len(taken))
    events = seq.timeline()
    b = np.array([events[r].b for r in order])
    radius = np.abs(k[:, len(t_s) // 2, 1:]).sum(axis=1)
    b_echo = []
    for n in range(etl):
        at = np.flatnonzero(echo == n)
        if np.ptp(b[at]) > MAX_B_SPREAD:
            raise refuse("the diffusion weighting varies between lines")
        b_echo.append(float(b[at[radius[at].argmin()]]))
    since = t_s - tau
    return {
        "echo": echo,
        "flip": of(taken[0]["exc"], "flip_deg"),
        "refocus": [of(i, "flip_deg") for i in taken[0]["ref"]],
        "inversion": None if taken[0]["inv"] is None else inversion_deg,
        # The angle of a pulse that turns the echo after the last refocusing pulse, which is not read, back to z.
        "restore": of(taken[0]["back"], "flip_deg") if restored else None,
        "ti": ti,
        "esp": esp,
        "tr": lengths[0],
        # Both count from the echo: the decay up to it is in the amplitude.
        "t": since,
        "dephasing": since,
        "kx": k[0, :, 0],
        "ky": k[:, 0, 1],
        "kz": k[:, 0, 2],
        "k": np.concatenate([np.asarray(readouts[r]["q"]) for r in order]),
        "t_s": np.concatenate([np.asarray(readouts[r]["t_s"]) for r in order]),
        "dwell": float(readouts[order[0]]["dwell_s"]),
        "phase": np.asarray(phases),
        # Of each line, its readout, its train and the excitation of that; the pulses of every train.
        "readouts": np.asarray(order),
        "shot": np.repeat(np.arange(len(taken)), etl),
        "excitations": np.repeat(counted[[s["exc"] for s in taken]], etl),
        "pulses": np.asarray([[s["exc"], *s["ref"]] for s in taken]),
        "first": next(i for i, s in enumerate(shots) if s["read"]),
        "b": max(b_echo),
        "b_echo": b_echo,
    }


def _at_echo(shots: list[dict], periods: list[dict], i: int) -> bool:
    """Whether pulse ``i`` lies at the echo of the refocusing pulse before it, as far from it as the
    excitation of the train is from its first one."""
    if not shots or not shots[-1]["ref"] or shots[-1]["ref"][-1] != i - 1:
        return False
    return abs(periods[i - 1]["dt_s"] - periods[shots[-1]["exc"]]["dt_s"]) < 1e-9


def _train_from_unit_mz(
    angle: Any, refocus: list[Any], e1: Any, e2: Any, back: Any = None
) -> tuple[Any, Any]:
    """The echoes ``(echo, 2, cell)`` and the order-zero ``Mz`` at the end of the train,
    ``(2, cell)``, from ``Mz`` of 0 and of 1 before the excitation ``angle``. ``e1`` and ``e2``
    are the relaxation over half an echo spacing. ``back`` is the angle of a pulse that turns the
    last echo to z."""
    import torch

    m = torch.tensor([[0.0], [1.0]], device=angle.device)
    plus = angle.new_zeros((len(refocus) + 1, 2, angle.shape[-1]))
    minus, z = plus.clone(), plus.clone()
    plus[0], z[0] = torch.sin(angle) * m, torch.cos(angle) * m
    regrown = 1.0 - e1

    def half_spacing(to_pulse: bool) -> None:
        nonlocal plus, minus, z
        plus, minus, z = plus * e2, minus * e2, z * e1
        z[0] += regrown
        # One dephasing order: F- down, F+ up, and F+(0) the conjugate of the F- that reaches order zero.
        # At an echo that comes from the excitation, along the axis of the pulses; at a pulse it comes
        # from what was longitudinal, across it, and changes sign.
        minus = torch.cat([minus[1:], torch.zeros_like(minus[:1])])
        plus = torch.cat([-minus[:1] if to_pulse else minus[:1], plus[:-1]])

    echoes = []
    for a in refocus:
        half_spacing(True)
        cos2, sin2 = torch.cos(0.5 * a) ** 2, torch.sin(0.5 * a) ** 2
        sin, cos = torch.sin(a), torch.cos(a)
        plus, minus, z = (
            cos2 * plus + sin2 * minus + sin * z,
            sin2 * plus + cos2 * minus - sin * z,
            0.5 * sin * (minus - plus) + cos * z,
        )
        half_spacing(False)
        echoes.append(plus[0])
    end = z[0] if back is None else torch.cos(back) * z[0] + torch.sin(back) * echoes[-1]
    return torch.stack(echoes), end


def steady_train(a: dict, t1_s: Any, t2_s: Any, b1: Any) -> tuple[Any, Any, Any, float]:
    """``(echoes (echo, cell) per unit density, Mz before the excitation, its gain per repetition,
    wait after the train in s)`` at the steady state of the repetition ``a`` of flat cells."""
    import torch

    rad = math.pi / 180.0
    span = len(a["refocus"]) * a["esp"]
    echoes, z = _train_from_unit_mz(
        a["flip"] * rad * b1,
        [r * rad * b1 for r in a["refocus"]],
        torch.exp(-0.5 * a["esp"] / t1_s),
        torch.exp(-0.5 * a["esp"] / t2_s),
        None if a["restore"] is None else a["restore"] * rad * b1,
    )
    # Mz at the excitation is lift + keep * m, with m at the start of the repetition.
    lift, keep = torch.zeros_like(t1_s), torch.ones_like(t1_s)
    if a["inversion"] is not None:
        left = torch.exp(-a["ti"] / t1_s)
        lift, keep = 1.0 - left, torch.cos(a["inversion"] * rad * b1) * left
    wait = a["tr"] - a["ti"] - span
    rest = torch.exp(-wait / t1_s)
    dz = z[1] - z[0]
    gain = rest * dz * keep
    m = (1.0 - rest * (1.0 - z[0] - dz * lift)) / (1.0 - gain)
    return echoes[:, 0] + (lift + keep * m) * (echoes[:, 1] - echoes[:, 0]), m, gain, wait


def echo_amplitudes(a: dict, adc_known: bool, ideal_spoiling: bool) -> Callable[..., Any]:
    """``amplitude(layer, maps, b1)``: the echoes of one layer's cells, ``(echo, h, w)``
    float32, at the steady state. Empty cells are not simulated."""
    import torch

    def amplitude(layer: int, maps: Any, b1: Any) -> Any:
        refuse_tensor(maps, "the closed form of a fast spin echo")
        at = (maps.pd > 0).flatten().nonzero().flatten()
        t1, t2, pd, b1 = (v.flatten()[at] for v in (maps.t1_ms, maps.t2_ms, maps.pd, b1))
        if bool(((t1 <= 0) | (t2 <= 0)).any()):
            raise ValueError("closed form: a cell has pd > 0 but t1_ms or t2_ms <= 0")
        t1, t2 = t1 * 1e-3, t2 * 1e-3
        unit, m, gain, wait = steady_train(a, t1, t2, b1)
        if at.numel():
            away = (1.0 - m).abs() * gain.abs() ** a["first"] / m.abs().clamp_min(1e-12)
            if not float(away.max()) <= MAX_TRANSIENT:
                raise refuse(
                    f"the first line is {float(away.max()):.1e} from the steady state (at most "
                    f"{MAX_TRANSIENT:.0e}): the transient is not served, add dummy repetitions"
                )
            if not ideal_spoiling:
                survives = float(torch.exp(-wait / t2).max())
                if survives > MAX_SURVIVAL:
                    raise refuse(
                        f"{survives:.2f} of the transverse magnetisation survives to the next "
                        f"repetition (at most {MAX_SURVIVAL}); a sequence read with ideal_spoiling=True "
                        "(read_pulseq) takes the signal as if none did"
                    )
        s = pd * unit[: len(a["b_echo"])]
        if adc_known and a["b"] > 0:
            b = s.new_tensor(a["b_echo"])
            s = s * torch.exp(-b[:, None] * maps.adc.flatten()[at])
        out = s.new_zeros((len(s), maps.pd.numel()))
        out[:, at] = s
        return out.unflatten(1, maps.pd.shape)

    return amplitude
