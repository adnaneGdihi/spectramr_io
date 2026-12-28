"""Small scans of the written sequence families and references for their signals. SIMULATED data."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
from _twin_helpers import uniform_maps
from spectramr_io import _native
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_encoding import encode
from spectramr_io.sequence_library import write_sequence
from spectramr_io.sequence_pathway import pulse_times

N, FOV = 16, (224.0, 224.0)
GEOMETRY: dict[str, Any] = {"matrix": (N, N), "fov_mm": FOV, "slice_mm": 5.0}
SCANNER = ScannerCondition(3.0, 1, coil_seed=None)
T1, T2 = 700.0, 90.0
GAMMA = 42.576e6
RASTER = 1e-5


def written(family, **options):
    return write_sequence(family, **{**GEOMETRY, **options})


def times_of(text):
    return pulse_times(read_pulseq(text.encode()))


def scan(family, maps=None, *, ideal=False, orders=None, min_amplitude=1e-3, **options):
    """``(encoding, signal)`` of a play of ``family``."""
    code = encode(written(family, **options), ideal_spoiling=ideal, orders=orders)
    maps = tissue() if maps is None else maps
    out = play(
        code.sequence, maps, SCANNER, matrix=code_matrix(options), noise_seed=None,
        min_amplitude=min_amplitude,
    )  # fmt: skip
    return code, out.signal


def code_matrix(options):
    return options.get("matrix", (N, N))


def on_cuda(maps):
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm")
    return replace(maps, **{n: getattr(maps, n).cuda() for n in names})


def tissue(**kw):
    return uniform_maps(N, N, **{"t1": T1, "t2": T2, "pd": 1.0, "adc": 0.0, **kw})


def centre(kspace):
    """The signal per unit density of a uniform object."""
    return complex(kspace[0, N // 2, N // 2]) / N


def e(t, tau):
    return math.exp(-t / tau)


def spoiled_shots(shots, *, period, events, t1=T1):
    """``Mz`` before every excitation of the last of ``shots``: ``events`` are ``(ms, flip deg)`` within a ``period``,
    a flip of 180 an ideal inversion, with the transverse magnetisation gone after each."""
    mz, seen = 1.0, []
    for _ in range(shots):
        t, seen = 0.0, []
        for at, flip in events:
            mz = 1 + (mz - 1) * e(at - t, t1)
            seen.append(mz)
            mz, t = mz * math.cos(math.radians(flip)), at
        mz = 1 + (mz - 1) * e(period - t, t1)
    return seen


def bloch(text, z_m, v_m_s, until_s, *, plane_m=0.0, at=(0.0, 0.0)):
    """The magnetisation at ``until_s`` of spins that move along z from ``z_m`` with ``v_m_s`` at ``(x, y)`` ``at``,
    without relaxation: rotations of 10 us from the samples of the file, in the frame of a spin at rest in
    the plane ``plane_m``."""
    seq = read_pulseq(text.encode())
    g = seq.gradients(RASTER, duration_s=until_s) * GAMMA
    moment = np.concatenate([np.zeros((1, 3)), np.cumsum((g[1:] + g[:-1]) / 2 * RASTER, axis=0)])
    b = np.zeros(len(g) - 1, complex)
    for (t, _), p in zip(times_of(text), _native.sequence_pulses(seq.native), strict=True):
        times = t + p["t_s"]
        if times[-1] >= until_s:
            break
        since = p["t_s"] - p["t_s"][0] + p["dt_s"][0] / 2
        turned = 2 * np.pi * p["offset_hz"] * since + p["phase_rad"]
        turned -= 2 * np.pi * plane_m * np.interp(times / RASTER, np.arange(len(g)), moment[:, 2])
        value = (p["re"] + 1j * p["im"]) * np.exp(1j * turned) * p["dt_s"] / RASTER
        np.add.at(b, (times / RASTER).astype(int), value)
    g, m = (g[1:] + g[:-1]) / 2, np.tile([0.0, 0.0, 1.0], (len(z_m), 1))
    aside = g[:, 0] * at[0] + g[:, 1] * at[1]
    for i in range(len(g)):
        f = g[i, 2] * (z_m + v_m_s * (i + 0.5) * RASTER - plane_m) + aside[i]
        axis = np.stack([np.full_like(f, b[i].real), np.full_like(f, b[i].imag), f], 1)
        size = np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-30)
        k, turn = axis / size, 2 * np.pi * size * RASTER
        m = (
            m * np.cos(turn) + np.cross(k, m) * np.sin(turn)
            + k * (k * m).sum(1, keepdims=True) * (1 - np.cos(turn))
        )  # fmt: skip
    return m
