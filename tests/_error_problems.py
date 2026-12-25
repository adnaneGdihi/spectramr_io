"""Smooth objects, hand-built sequences and independent dense sums for the scanner error and
volume tests. SIMULATED data."""

import dataclasses
import math

import numpy as np
import torch
from _sequence_helpers import PULSE, RAMP, Builder
from _twin_helpers import uniform_maps
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition

FOV = 0.224
HEAD = ScannerCondition(3.0, 1, coil_seed=None)


def cells(n, os=2):
    """Cell centres in m along one axis; pixel ``n // 2`` is at 0."""
    return ((np.arange(n * os) + 0.5) / os - n // 2 - 0.5) / n * FOV


def blob_maps(n, rot=None, d=(0.0, 0.0), *, t1=100.0, t2=30.0):
    """Two Gaussian blobs of proton density, moved by ``r -> rot r + d`` (2 x 2, m)."""
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    r = np.stack([x - d[0], y - d[1]])
    if rot is not None:
        r = np.einsum("ab,bhw->ahw", np.asarray(rot).T, r)
    px = FOV / n
    pd = 0.0
    for cx, cy, s, a in ((1.5, 0.5, 1.1, 1.0), (-1.5, -1.0, 1.0, 0.6)):
        pd = pd + a * np.exp(-((r[0] - cx * px) ** 2 + (r[1] - cy * px) ** 2) / (2 * (s * px) ** 2))
    maps = uniform_maps(n, n, t1=t1, t2=t2, adc=0.0)
    maps.pd = torch.from_numpy(pd.astype(np.float32))
    return maps


def gradient_lines(n, *, flip=90.0, tr=2_000_000, dwell=20):
    """A gradient echo with full recovery between lines, without crushers: one coherence, the one
    just excited, so ``out.k`` is its whole k."""
    b, half = Builder(), (n / 2 + 0.5 + RAMP / dwell / 2) / FOV
    for i in range(n):
        b.pulse(flip)
        b.grad(1000, x=-half, y=(i - n // 2) / FOV)
        b.wait(2000)
        b.read(n, dwell, FOV)
        b.wait(tr - PULSE - 1000 - 2000 - n * dwell - 2 * RAMP)
    return b.sequence()


def selective(n, flip, *, pulse_us=1000, gz=1000 / 0.005, dwell=20):
    """A rectangular pulse of ``pulse_us`` on a z gradient ``gz`` (Hz/m), rephased, one readout of
    the k-space centre line."""
    half = (n / 2 + 0.5 + RAMP / dwell / 2) / FOV
    rephase = -gz * (pulse_us + RAMP) / 2 * 1e-6
    ramp = 100
    amp = rephase / (1100 * 1e-6)
    flat = n * dwell
    read_amp = 1 / (FOV * dwell * 1e-6)
    blocks = [
        f"1 {(pulse_us + 2 * ramp) // 10} 1 0 0 1 0 0",
        f"2 {(1000 + 2 * ramp) // 10} 0 2 0 3 0 0",
        f"3 {(flat + 2 * ramp) // 10} 0 4 0 0 1 0",
    ]
    trap = [
        f"1 {gz!r} {ramp} {pulse_us} {ramp} 0",
        f"2 {-half / (1100 * 1e-6)!r} {ramp} 1000 {ramp} 0",
        f"3 {amp!r} {ramp} 1000 {ramp} 0",
        f"4 {read_amp!r} {ramp} {flat} {ramp} 0",
    ]
    text = "\n".join(
        ["[VERSION]", "major 1", "minor 5", "revision 0", "", "[DEFINITIONS]",
         "AdcRasterTime 1e-07", "BlockDurationRaster 1e-05", "GradientRasterTime 1e-05",
         "RadiofrequencyRasterTime 1e-06", "", "[BLOCKS]", *blocks, "", "[RF]",
         f"1 {flip / 360.0 / (pulse_us * 1e-6)!r} 1 2 3 {pulse_us / 2} {ramp} 0 0 0 0 e", "",
         "[TRAP]", *trap, "", "[ADC]", f"1 {n} {dwell * 1000} {ramp} 0 0 0 0 0", "", "[SHAPES]",
         "", "shape_id 1", "num_samples 2", "1", "1", "", "shape_id 2", "num_samples 2", "0", "0",
         "", "shape_id 3", "num_samples 2", "0", str(pulse_us), ""]
    )  # fmt: skip
    return read_pulseq(text.encode())


def volume_lines(nz, n, slab, *, flip=60.0, dwell=20):
    """A 3-D gradient echo: every ``(kz, ky)``, one coherence each, full recovery."""
    b, half = Builder(), (n / 2 + 0.5 + RAMP / dwell / 2) / FOV
    for kz in range(nz):
        for ky in range(n):
            b.pulse(flip)
            b.grad(1000, x=-half, y=(ky - n // 2) / FOV, z=(kz - nz // 2) / slab)
            b.wait(2000)
            b.read(n, dwell, FOV)
            b.wait(2_000_000 - PULSE - 3000 - n * dwell - 2 * RAMP)
    return b.sequence()


def dense(out, *, n, pd, t2_ms, flip, b1, f_hz, coils, z_m, dz_m, weight, slice_axis=True):
    """The samples of single coherences summed cell by cell in float64. ``pd``, ``b1``, ``f_hz``
    are ``(L, h, w)`` and ``coils`` ``(coil, L, h, w)``; ``weight`` scales a layer."""
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    k, t = out.k_played if out.k_played is not None else out.k, out.t_s
    scale = weight / (4 * n)
    total = np.zeros((coils.shape[0], len(t)), np.complex128)
    for layer, z in enumerate(z_m):
        phase = (
            np.outer(k[:, 0], x.ravel())
            + np.outer(k[:, 1], y.ravel())
            + np.outer(k[:, 2], np.full(x.size, z))
        )
        phase += np.outer(t, f_hz[layer].ravel())
        m = pd[layer].ravel() * np.sin(math.radians(flip) * b1[layer].ravel())
        sig = np.exp(-2j * math.pi * phase) * np.exp(-t / (t2_ms * 1e-3))[:, None] * m
        if slice_axis:
            sig = sig * np.sinc(k[:, 2] * dz_m)[:, None]
        for c in range(coils.shape[0]):
            total[c] += scale * (sig @ coils[c, layer].ravel())
    return total


def relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


__all__ = [
    "FOV", "HEAD", "PULSE", "RAMP", "blob_maps", "cells", "dataclasses", "dense",
    "gradient_lines", "relative", "selective", "volume_lines",
]  # fmt: skip
