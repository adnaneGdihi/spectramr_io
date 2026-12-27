"""The fat pulse against a Bloch integration of its own and against scans of maps weighed by hand."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io.fat_pulse import FatPulse, pulse_weight
from spectramr_io.patient_field import carry_b0
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_maps import FAT_PPM, TissueMaps, slab

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=NEEDS)]
GAMMA = 42.577
FIELD, MATRIX, FOV = 3.0, (16, 16), (160.0, 160.0)


def bloch(pulse, field_t, t1_ms, t2_ms, ppm, b0_hz, b1, tr_ms, flip_deg, steady):
    """Mz before the excitation over that without the pulse, by 4000 rotations of a 3-vector."""
    n = 4000
    dt = pulse.pulse_ms * 1e-3 / n
    width = pulse.bandwidth_hz or abs(pulse.offset_ppm) * GAMMA * field_t
    t = (np.arange(n) + 0.5) * dt - pulse.pulse_ms * 5e-4
    shape = np.exp(-np.pi * (width * t) ** 2)
    angle = np.radians(pulse.flip_deg) * shape / shape.sum() * b1
    turn = 2 * math.pi * (b0_hz + (ppm - pulse.offset_ppm) * GAMMA * field_t) * dt
    e1, e2 = math.exp(-dt * 1e3 / t1_ms), math.exp(-dt * 1e3 / t2_ms)
    c, s = math.cos(turn), math.sin(turn)
    flip = math.cos(math.radians(flip_deg * b1))
    rest = tr_ms - pulse.pulse_ms - pulse.delay_ms

    def grown(z, ms):
        return 1 - (1 - z) * math.exp(-ms / t1_ms)

    def pulsed(z):
        x, y = 0.0, 0.0
        for a in angle:
            y, z = math.cos(a) * y - math.sin(a) * z, math.sin(a) * y + math.cos(a) * z
            x, y, z = (c * x - s * y) * e2, (s * x + c * y) * e2, 1 - (1 - z) * e1
        return z

    def cycle(z, on):
        """Mz before an excitation from that before the last one."""
        z = grown(z * flip, rest) if steady else z
        return grown(pulsed(z) if on else grown(z, pulse.pulse_ms), pulse.delay_ms)

    if not steady:
        return cycle(1.0, True) / cycle(1.0, False)
    # A cycle is z -> a + b z.
    ends = [cycle(0.0, on) / (1 - cycle(1.0, on) + cycle(0.0, on)) for on in (True, False)]
    return ends[0] / ends[1]


def grid(v, device="cpu", n=32):
    return torch.as_tensor(v, dtype=torch.float32, device=device).expand(n, n).contiguous()


def maps_of(device, ppm, t1=800.0, pd=1.0, n=32):
    given = {"t1_ms": t1, "t2_ms": 70.0, "pd": pd, "adc": 0.0, "ppm": ppm}
    return TissueMaps(
        labels=torch.zeros((n, n), dtype=torch.int64, device=device), lesion=grid(0.0, device, n),
        adc_known=False, field_t=FIELD, fov_mm=FOV, slice_mm=5.0, label_names=("one",),
        oversample=n // MATRIX[0], **{k: grid(v, device, n) for k, v in given.items()},
    )  # fmt: skip


def scanner_of(pulse, errors=None, **more):
    errors = ScannerErrors(fat_suppression=pulse, **(errors or {}))
    return ScannerCondition(field_t=FIELD, errors=errors, coil_seed=3, **more)


def sequence(family="gradient_echo", **more):
    given = {"tr_ms": 60.0, "te_ms": 8.0, "flip_deg": 30.0} if family == "gradient_echo" else {}
    return parsed_sequence(family, matrix=MATRIX, fov_mm=FOV, **{"slice_mm": 5.0, **given, **more})


def apart(got, want):
    return float((got - want).abs().square().sum().sqrt() / want.abs().square().sum().sqrt())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cycle", ["each", "single", "every"])
def test_the_weight_is_that_of_the_bloch_equations(device, cycle):
    pulse = FatPulse(every_ms=70.0 if cycle == "every" else None)
    seq = sequence() if cycle == "each" else sequence("echo_planar", te_ms=30.0)
    fields = (-440.0, -150.0, 0.0, 90.0, 440.0)
    cells = [(p, f, b) for p in (0.0, -3.45) for f in fields for b in (0.7, 1.0)]
    ppm, b0, b1 = (np.resize(v, 32) for v in zip(*cells, strict=True))
    t1 = np.where(ppm < -1, 380.0, 1200.0)
    scanner = scanner_of(pulse, b0_hz=grid(b0, device), b1_scale=grid(b1, device))
    got = pulse_weight(seq, [maps_of(device, ppm, t1)], scanner)[0, 5].cpu().numpy()
    known = {"each": (60.0, 30.0, True), "single": (400.0, 0.0, False), "every": (70.0, 0.0, True)}
    ran = 0
    for i in range(len(cells)):
        want = bloch(pulse, FIELD, t1[i], 70.0, ppm[i], b0[i], b1[i], *known[cycle])
        assert got[i] == pytest.approx(want, abs=3e-3), (cycle, cells[i])
        ran += 1
    assert ran == 20


def test_what_it_does_to_fat_and_water():
    seq, field = sequence("echo_planar", te_ms=30.0), torch.zeros(32, 32)
    field[:, 16:] = -3.45 * GAMMA * FIELD

    def of(ppm, every=70.0):
        maps = maps_of("cpu", ppm, 380.0 if ppm else 1200.0)
        return pulse_weight(seq, [maps], scanner_of(FatPulse(every_ms=every), b0_hz=field))[0, 0]

    fat, water = of(-3.45), of(0.0)
    assert abs(float(fat[0])) < 0.05 and 0.90 < float(water[0]) < 0.96
    # A field as large as the shift: fat is missed and most of the water is taken.
    assert float(fat[-1]) > 0.97 and abs(float(water[-1])) < 0.2
    # From equilibrium the same pulse leaves fat inverted.
    assert float(of(-3.45, None)[0]) == pytest.approx(-0.29, abs=0.03)


CALLS = {
    "scan": (scan, "kspace", {}), "cells": (play, "signal", {"matrix": MATRIX}),
    "tissues": (play, "signal", {"matrix": MATRIX, "method": "tissues"}),
}  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("call", CALLS)
def test_a_scan_is_that_of_the_weighed_maps(device, call):
    run, name, kw = CALLS[call]
    seq = (
        sequence("spin_echo", tr_ms=300.0, te_ms=20.0, dwell_us=20.0)
        if call == "scan"
        else sequence()
    )
    fat = np.where(np.arange(32) < 12, -3.45, 0.0)
    maps = maps_of(device, fat, np.where(fat < 0, 380.0, 1200.0))
    scanner = scanner_of(
        FatPulse(flip_deg=170.0), b0_hz=grid(torch.linspace(-300, 300, 32), device)
    )
    weight = pulse_weight(seq, [maps], scanner)[0]
    assert bool((weight < 0).any()) and bool((weight > 0.9).any())
    plain = replace(scanner, errors=None)

    def of(w, seed):
        return getattr(run(seq, replace(maps, pd=w), plain, noise_seed=seed, **kw), name)

    want = of(weight.clamp(min=0), 5) - of((-weight).clamp(min=0), None)
    got = getattr(run(seq, maps, scanner, noise_seed=5, **kw), name)
    assert apart(got, want) < 1e-6
    assert apart(got, of(maps.pd, 5)) > 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("run", [scan_volume, play_volume])
def test_a_volume_weighs_every_layer(device, run):
    nz = 4
    seq = sequence(slice_mm=20.0, partitions=nz)
    kinds = [(-3.45, 380.0) if i % 2 else (0.0, 1200.0) for i in range(nz)]
    layers = [maps_of(device, *kind) for kind in kinds]
    field = torch.linspace(-200, 0, nz, device=device)[:, None, None].repeat(1, 32, 32)
    scanner = scanner_of(FatPulse(flip_deg=170.0), b0_hz=field)
    kw = {"matrix": (nz, *MATRIX), "slab_mm": 20.0, "noise_seed": None}
    if run is scan_volume:
        kw["ideal_spoiling"] = True
    weight = pulse_weight(seq, layers, scanner)

    def of(w):
        some = [replace(m, pd=v.clamp(min=0)) for m, v in zip(layers, w, strict=True)]
        return run(seq, some, replace(scanner, errors=None), **kw).signal

    assert bool((weight < 0).any())
    want = of(weight) - of(-weight)
    for given in (layers, slab(layers)):
        assert apart(run(seq, given, scanner, **kw).signal, want) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_the_field_of_the_tissue_moves_and_that_of_the_scanner_stays(device):
    seq, hz = sequence(), grid(torch.linspace(-450, 450, 32), device)
    table = np.zeros((16, 3))
    table[:, 0] = 20.0
    moved = {"motion": Motion(table, np.zeros((16, 3)))}
    maps = maps_of(device, 0.0, 1200.0)
    carried = [carry_b0(maps, hz)]
    still = pulse_weight(seq, carried, scanner_of(FatPulse()))
    assert torch.equal(pulse_weight(seq, carried, scanner_of(FatPulse(), moved)), still)
    # 20 mm are four cells: a cell is in the scanner's field of the place four further on.
    got = pulse_weight(seq, [maps], scanner_of(FatPulse(), moved, b0_hz=hz))[0]
    there = pulse_weight(seq, [maps], scanner_of(FatPulse(), b0_hz=hz))[0]
    inner = (slice(8, 24), slice(8, 20))
    assert float((got - there.roll(-4, 1))[inner].abs().max()) < 1e-3
    assert float((got - there)[inner].abs().max()) > 0.1


def test_refusals_and_the_share_as_before():
    seq, maps = sequence(), maps_of("cpu", np.where(np.arange(32) < 12, -3.45, 0.0))
    kw = {"matrix": MATRIX, "noise_seed": None}
    wrong = {"flip_deg": 0.0, "pulse_ms": -1.0, "bandwidth_hz": 0.0, "offset_ppm": 0.0}
    for name, value in {**wrong, "delay_ms": -1.0, "every_ms": 5.0}.items():
        with pytest.raises(ValueError, match=name):
            FatPulse(**{name: value})
    with pytest.raises(ValueError, match="leaves .* ms between"):
        play(sequence(tr_ms=20.0), maps, scanner_of(FatPulse()), **kw)
    inversion = sequence("inversion_recovery", tr_ms=900.0, te_ms=15.0, ti_ms=300.0)
    with pytest.raises(ValueError, match="inversion"):
        play(inversion, maps, scanner_of(FatPulse()), **kw)
    shots = excitations(seq)
    motion = {"motion": Motion(np.linspace([0, 0, 0], [9, 0, 0], shots), np.zeros((shots, 3)))}
    field = grid(torch.linspace(-9, 9, 32))
    with pytest.raises(ValueError, match="carry_b0"):
        play(seq, maps, scanner_of(FatPulse(), motion, b0_hz=field), **kw)
    # Without a map the pulse is the same in every pose.
    play(seq, maps, scanner_of(FatPulse(), motion), **kw)
    by_hand = replace(maps, pd=maps.pd * torch.where(maps.ppm < FAT_PPM, 1.0 - 0.7, 1.0))
    want = play(seq, by_hand, scanner_of(1e-30), **kw).signal
    assert torch.equal(play(seq, maps, scanner_of(0.7), **kw).signal, want)
