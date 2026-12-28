"""The signal of a played sequence as a sum over points that move: the Bloch equations of hard pulses point by
point, with the gradients of the file integrated along the way of each. No coherences, no cells."""

import numpy as np
from spectramr_io import _native

STEP = 5e-6


def _first(seq):
    """The pulse that excites what the first readout reads."""
    roles = _native.sequence_pulse_roles(seq.native)
    return [i for i, (e, _) in enumerate(roles) if e][seq.timeline()[0].repetition]


def signal(seq, field_t, way, weights, t1_s, t2_s, scale=None, hz=None):
    """``(readout, sample)``. ``way(t)`` gives ``(n, 3)`` m for one time in s, linear over each raster step;
    ``scale(pulse, z_m)`` the flip angle over the nominal one, and ``hz(r)`` the off-resonance at a place."""
    periods, readouts = _native.sequence_periods(seq.native, field_t)
    since = np.concatenate([[0.0], np.cumsum([p["dt_s"] for p in periods])])
    start = since + seq.timeline()[0].t_excitation_s - since[_first(seq)]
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


def steady_flow(seq, field_t, points, velocity, weights, t1_s, t2_s, scale, chunk=50_000):
    """``signal`` of ``points`` that all go at ``velocity`` m/s, whose phase over a period is
    ``int g.(r + v t) dt``, summed once from the gradients of the file. So it takes many more points, which the crushers
    of an echo train need: their moments leave a random sum of the size ``1 / sqrt(n)``."""
    periods, readouts = _native.sequence_periods(seq.native, field_t)
    start = np.concatenate([[0.0], np.cumsum([p["dt_s"] for p in periods])])
    start += seq.timeline()[0].t_excitation_s - start[_first(seq)]
    inside = [[n for n, r in enumerate(readouts) if r["period"] == i] for i in range(len(periods))]
    moments = []
    for t0, p in zip(start, periods, strict=False):
        steps = round(p["dt_s"] / STEP)
        g = np.asarray(seq.native.gradients(t0 + 0.5 * STEP, STEP, steps)) * STEP
        late = g * ((np.arange(steps) + 0.5) * STEP)[:, None]
        moments.append([np.concatenate([np.zeros((1, 3)), np.cumsum(v, 0)]) for v in (g, late)])
    out = np.zeros((len(readouts), len(readouts[0]["t_s"])), complex)
    for some in range(0, len(points), chunk):
        r0, w = points[some : some + chunk], weights[some : some + chunk]
        m, z = np.zeros(len(r0), complex), np.ones(len(r0))
        for i, p in enumerate(periods):
            at = r0 + velocity * start[i]
            a, e = np.radians(p["flip_deg"]) * scale(i, at[:, 2]), np.exp(1j * p["phase_rad"])
            m, z = (
                np.cos(a / 2) ** 2 * m
                + e**2 * np.sin(a / 2) ** 2 * m.conj()
                - 1j * e * np.sin(a) * z,
                z * np.cos(a) + np.sin(a) * (np.conj(e) * m).imag,
            )
            q, late = moments[i]
            for n in inside[i]:
                t = readouts[n]["t_s"]
                k = np.round(t / STEP).astype(int)
                turns = at @ q[k].T + late[k] @ velocity
                seen = (w * m) @ np.exp(-2j * np.pi * turns)
                out[n] += 1j * np.exp(-1j * readouts[n]["phase_rad"]) * seen * np.exp(-t / t2_s)
            m = m * np.exp(-2j * np.pi * (at @ q[-1] + late[-1] @ velocity) - p["dt_s"] / t2_s)
            z = 1.0 + (z - 1.0) * np.exp(-p["dt_s"] / t1_s)
    return out
