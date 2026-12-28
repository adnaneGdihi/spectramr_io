"""The signal of a played sequence as a sum over points that move: the Bloch equations of hard pulses point by
point, with the gradients of the file integrated along the way of each. No coherences, no cells."""

import numpy as np
from spectramr_io import _native

STEP = 5e-6


def signal(seq, field_t, way, weights, t1_s, t2_s, scale=None, hz=None):
    """``(readout, sample)``. ``way(t)`` gives ``(n, 3)`` m for one time in s, linear over each raster step;
    ``scale(pulse, z_m)`` the flip angle over the nominal one, and ``hz(r)`` the off-resonance at a place."""
    periods, readouts = _native.sequence_periods(seq.native, field_t)
    roles = _native.sequence_pulse_roles(seq.native)
    since = np.concatenate([[0.0], np.cumsum([p["dt_s"] for p in periods])])
    event = seq.timeline()[0]
    first = [i for i, (e, _) in enumerate(roles) if e][event.repetition]
    start = since + event.t_excitation_s - since[first]
    n = len(way(start[0]))
    m, z = np.zeros(n, complex), np.ones(n)
    out = []
    for i, p in enumerate(periods):
        at = way(start[i])
        a = np.radians(p["flip_deg"]) * (1.0 if scale is None else scale(i, at[:, 2]))
        e = np.exp(1j * p["phase_rad"])
        m, z = (
            np.cos(a / 2) ** 2 * m + e**2 * np.sin(a / 2) ** 2 * m.conj() - 1j * e * np.sin(a) * z,
            z * np.cos(a) + np.sin(a) * (np.conj(e) * m).imag,
        )
        inside = [r for r in readouts if r["period"] == i]
        steps = round(p["dt_s"] / STEP)
        g = np.asarray(seq.native.gradients(start[i] + 0.5 * STEP, STEP, steps))
        turn, seen = np.zeros(n), {}
        wanted = {round(t / STEP): (id(r), j) for r in inside for j, t in enumerate(r["t_s"])}
        for k in range(steps):
            if k in wanted:
                seen[wanted[k]] = turn.copy()
            if g[k].any() or hz is not None:
                there = way(start[i] + (k + 0.5) * STEP)
                turn += STEP * (there @ g[k] + (0.0 if hz is None else hz(there)))
        for r in inside:
            left = weights * m * 1j * np.exp(-1j * r["phase_rad"])
            out.append([
                (left * np.exp(-2j * np.pi * seen[id(r), j])).sum() * np.exp(-t / t2_s)
                for j, t in enumerate(r["t_s"])
            ])  # fmt: skip
        m = m * np.exp(-2j * np.pi * turn - p["dt_s"] / t2_s)
        z = 1.0 + (z - 1.0) * np.exp(-p["dt_s"] / t1_s)
    return np.array(out)
