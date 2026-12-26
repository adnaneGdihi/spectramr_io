"""The signal of a played sequence as a sum over spins on points much finer than the cells: the Bloch
equations of hard pulses point by point, no coherences. A reference for what a cell of finite size
returns when the object turns."""

import numpy as np
from spectramr_io import _native


def signal(seq, field_t, points, weights, t1_s, t2_s, poses, of_excitation):
    """``(readout, sample)`` of ``points`` ``(n, 3)`` m in the object's frame, all of one tissue.
    ``poses`` are ``(R, d)`` (d in m), ``of_excitation`` the one every excitation takes."""
    periods, readouts = _native.sequence_periods(seq.native, field_t)
    m, z = np.zeros(len(points), complex), np.ones(len(points))
    out, excited = [], -1
    kinds = [p["excitation"] for p in _native.sequence_pulses(seq.native)]
    for i, p in enumerate(periods):
        excited += kinds[i]
        rot, shift = poses[of_excitation[max(excited, 0)]]
        at = points @ rot.T + shift
        a, e = np.radians(p["flip_deg"]), np.exp(1j * p["phase_rad"])
        m, z = (
            np.cos(a / 2) ** 2 * m + e**2 * np.sin(a / 2) ** 2 * m.conj() - 1j * e * np.sin(a) * z,
            z * np.cos(a) + np.sin(a) * (np.conj(e) * m).imag,
        )
        for r in readouts:
            if r["period"] == i:
                left = weights * m * 1j * np.exp(-1j * r["phase_rad"])
                turn = np.exp(-2j * np.pi * (at @ np.asarray(r["q"]).T))
                out.append((left @ turn) * np.exp(-r["t_s"] / t2_s))
        m = m * np.exp(-2j * np.pi * (at @ np.asarray(p["q"])) - p["dt_s"] / t2_s)
        z = 1.0 + (z - 1.0) * np.exp(-p["dt_s"] / t1_s)
    return np.array(out)
