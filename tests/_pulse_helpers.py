"""Maps, scans and an independent stepped Bloch reference for the tests of the full RF pulses."""

import dataclasses
from typing import Any

import numpy as np
import torch
from spectramr_io.full_pulses import FullPulses
from spectramr_io.pulse_rotation import PulseSamples
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_maps import TissueMaps

N, FOV, SLICE = 16, (160.0, 160.0), 5.0
SCANNER = ScannerCondition(1.5, n_coils=1, coil_seed=None)
GRE = {"tr_ms": 20.0, "te_ms": 6.0, "flip_deg": 20.0, "dummies": 2}


def sequence(family="gradient_echo", **kw):
    kw: dict[str, Any] = {"matrix": (N, N), "fov_mm": FOV, "slice_mm": SLICE, **(kw or GRE)}
    return parsed_sequence(family, **kw)


def maps(t1=800.0, t2=80.0, slice_mm=SLICE, scale=1.0, **kw):
    one = torch.ones(N, N)
    pd = torch.zeros(N, N)
    pd[3:12, 4:11] = 0.5 + torch.rand(9, 7, generator=torch.Generator().manual_seed(3))
    return TissueMaps(
        t1_ms=t1 * one, t2_ms=t2 * one, pd=scale * pd, adc=0 * one, ppm=0 * one, labels=None,
        lesion=None, label_names=(), adc_known=True, field_t=1.5, fov_mm=FOV, slice_mm=slice_mm,
        oversample=1, **kw,
    )  # fmt: skip


def scan(seq, object_maps=None, scanner=SCANNER, full=None, **kw):
    full = FullPulses() if full is None else full
    object_maps = maps() if object_maps is None else object_maps
    return play(seq, object_maps, scanner, matrix=(N, N), noise_seed=None, pulses=full, **kw).signal


def stack(seq, layers, scanner=SCANNER, full=None, **kw):
    """``seq`` through ``layers``, each ``slice_mm`` thick, as one voxel along z."""
    return play_volume(
        seq, layers, scanner, matrix=(1, N, N), slab_mm=layers[0].slice_mm * len(layers),
        noise_seed=None, pulses=full or FullPulses(), **kw,
    ).signal  # fmt: skip


def apart(a, b):
    return float((a - b).norm() / b.norm())


def samples_of(pulse, gz=0.0, grad=None, offset_hz=0.0):
    """A designed pulse as the rotations take it, its centre in the middle."""
    n, dt = len(pulse.rf_hz), pulse.dt_s
    if grad is None:
        grad = np.tile([0.0, 0.0, gz], (n, 1))
    before = np.clip(n * dt / 2 - np.arange(n) * dt, 0.0, dt)
    return PulseSamples(np.asarray(pulse.rf_hz, complex), grad, np.full(n, dt), before, offset_hz)


def stepped_bloch(samples, f_hz, b1, z_m=0.0, start=(0.0, 0.0, 1.0)):
    """``(Mx, My, Mz)`` at the centre-referred end of the pulse: Rodrigues' formula per sample about
    ``(B1, frequency)`` in the frame of the file, where a spin of positive frequency gains phase. The
    engine's frame is its mirror image, so My changes sign on the way in and out; it
    also counts the phase of B1 from the opposite side, a constant that no sample shows."""

    def turn(m, axis, seconds):
        size = np.linalg.norm(axis)
        if size == 0 or seconds == 0:
            return m
        k, angle = axis / size, 2 * np.pi * size * seconds
        return (
            m * np.cos(angle) + np.cross(k, m) * np.sin(angle) + k * (k @ m) * (1 - np.cos(angle))
        )

    x = f_hz - samples.offset_hz + samples.grad[:, 2] * z_m
    after = samples.dt_s - samples.before_s
    m = np.array([start[0], -start[1], start[2]], float)
    m = turn(m, np.array([0, 0, 1.0]), -float(x @ samples.before_s))
    for b, f, dt in zip(samples.b_hz * b1, x, samples.dt_s, strict=True):
        m = turn(m, np.array([-b.real, -b.imag, f]), dt)
    m = turn(m, np.array([0, 0, 1.0]), -float(x @ after))
    return np.array([m[0], -m[1], m[2]])


def on_cuda(m):
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm")
    return dataclasses.replace(m, **{n: getattr(m, n).cuda() for n in names})
