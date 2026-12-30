"""Fat of six lines against the closed form of its beat, the ways to scan it against each other, and what a
fat pulse and an ideal suppression leave of each line."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io.digitiser import Digitiser
from spectramr_io.echo_error import EchoError
from spectramr_io.fat_pulse import FatPulse, pulse_weight
from spectramr_io.fat_spectrum import (
    FAT_LINES,
    FAT_TRAIN,
    FatLine,
    fat_lines,
    line_parts,
    play_lines,
)
from spectramr_io.receive_band import ReceiveBand
from spectramr_io.scanner_errors import ScannerErrors, as_played
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_maps import TissueMaps, fat_cells, slab
from spectramr_io.tissue_ops import stack

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=NEEDS)]
MATRIX, FOV, FIELD = (16, 16), (160.0, 160.0), 3.0
ONE = ScannerCondition(field_t=FIELD, n_coils=1, coil_seed=None)


def uniform(ppm=-3.4, device="cpu", n=32, **more):
    grid = lambda v: torch.full((n, n), float(v), device=device)  # noqa: E731
    return TissueMaps(
        t1_ms=grid(380.0), t2_ms=grid(70.0), pd=grid(1.0), adc=grid(0.0), ppm=grid(ppm),
        labels=torch.zeros((n, n), dtype=torch.uint8, device=device), lesion=grid(0.0),
        adc_known=False, field_t=FIELD, fov_mm=FOV, slice_mm=5.0, label_names=("fat",), **more,
    )  # fmt: skip


def gradient_echo(te_ms, **more):
    given: Any = {"slice_mm": 5.0, "tr_ms": 40.0, "flip_deg": 30.0, "dummies": 0, **more}
    return parsed_sequence("gradient_echo", matrix=MATRIX, fov_mm=FOV, te_ms=te_ms, **given)


def spin_echo():
    return parsed_sequence(
        "spin_echo", matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, tr_ms=300.0, te_ms=20.0, dwell_us=20.0
    )


def apart(got, want):
    return float((got - want).abs().square().sum().sqrt() / want.abs().square().sum().sqrt())


def half(device="cpu"):
    """Fat on the left, water on the right."""
    maps = uniform(0.0, device)
    ppm = maps.ppm.clone()
    ppm[:, :14] = -3.4
    return replace(maps, ppm=ppm)


def test_the_table():
    assert sum(v.share for v in FAT_LINES) == pytest.approx(1.0, abs=1e-12)
    share = {v.name: v.share for v in FAT_LINES}
    assert share["allylic"] / share["methylene"] == pytest.approx(0.172)
    assert share["glycerol"] + share["olefinic"] == pytest.approx(0.086)
    for row in FAT_LINES:
        assert row.status == "assumption" or "10.1002/nbm.1622" in row.status


def test_the_beat_of_the_lines_is_the_closed_form():
    """The centre of k-space of a uniform object over the echo time, against one line of fat."""
    for te in (4.0, 4.6, 6.0, 9.2):
        seq = gradient_echo(te)
        kw: Any = {"matrix": MATRIX, "noise_seed": None}
        lines = play_lines(seq, uniform(), ONE, **kw)
        one = play(seq, uniform(), ONE, **kw)
        at = int(np.argmax(np.abs(one.signal[0].numpy())))
        t = float(one.t_s[at])
        turn = [2 * math.pi * 42.577 * FIELD * (v.ppm - 1.3) * t for v in FAT_LINES]
        want = sum(v.share * np.exp(-1j * a) for v, a in zip(FAT_LINES, turn, strict=True))
        got = complex(lines.signal[0, at] / one.signal[0, at])
        assert min(abs(got - want), abs(got - want.conjugate())) < 2e-3, te
        assert abs(want) < 0.97


@pytest.mark.parametrize("device", DEVICES)
def test_a_slab_of_lines_is_the_sum_of_its_plays(device):
    maps, seq = half(device), spin_echo()
    whole = scan(seq, fat_lines(maps), ONE, noise_seed=4).kspace
    parts = [scan(seq, p, ONE, noise_seed=None).kspace for p in line_parts(maps)]
    noise = scan(seq, replace(maps, pd=maps.pd * 0), ONE, noise_seed=4).kspace
    assert apart(whole, sum(parts) + noise) < 1e-5
    # On resonance at the echo all lines add: the sum is that of one line at k = 0.
    assert float(fat_lines(maps).pd.sum()) == pytest.approx(float(maps.pd.sum()), rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_a_volume_of_lines(device):
    nz = 4
    seq = gradient_echo(5.0, slice_mm=20.0, partitions=nz)
    kw: Any = {"matrix": (nz, *MATRIX), "slab_mm": 20.0}
    layers = [half(device), uniform(0.0, device), half(device), half(device)]
    got = play_lines(seq, layers, ONE, noise_seed=2, run=play_volume, **kw).signal
    parts = [play_volume(seq, p, ONE, noise_seed=None, **kw).signal for p in line_parts(layers)]
    dark = [replace(m, pd=m.pd * 0) for m in layers]
    want = sum(parts) + play_volume(seq, dark, ONE, noise_seed=2, **kw).signal
    assert apart(got, want) < 1e-5


def test_off_is_the_object_as_it_was():
    water = uniform(0.0)
    assert fat_lines(water) is water
    one = (replace(FAT_LINES[0], share=1.0),)
    seq = gradient_echo(5.0)
    kw: Any = {"matrix": MATRIX, "noise_seed": 1}
    assert torch.equal(
        play_lines(seq, half(), ONE, lines=one, **kw).signal, play(seq, half(), ONE, **kw).signal
    )


@pytest.mark.parametrize("device", DEVICES)
def test_fat_in_a_train_decays_in_two_parts(device):
    """Echo by echo the closed form of the two parts, as a slab and as a sum of plays; water keeps its T2."""
    assert sum(v.share for v in FAT_TRAIN) == pytest.approx(1.0)
    fat = fat_lines(uniform(device=device), FAT_TRAIN)

    def left(te):
        seq = parsed_sequence("spin_echo", matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, tr_ms=4000.0, te_ms=te, dwell_us=20.0)  # fmt: skip
        return float(scan(seq, fat, ONE, noise_seed=None).kspace.abs().max())

    want = [sum(v.share * math.exp(-te / v.t2_ms) for v in FAT_TRAIN if v.t2_ms) for te in (20.0, 45.0, 200.0)]  # fmt: skip
    got = [left(te) for te in (20.0, 45.0, 200.0)]
    assert [g / got[0] for g in got] == pytest.approx([w / want[0] for w in want], rel=1e-2)
    maps = half(device)
    parts = line_parts(maps, FAT_TRAIN)
    water = ~fat_cells(maps)
    assert all(torch.equal(p.t2_ms[water], maps.t2_ms[water]) for p in parts)
    assert parts[1].record["fat_lines"]["slow"][3] == 191.0
    seq = spin_echo()
    whole = scan(seq, fat_lines(maps, FAT_TRAIN), ONE, noise_seed=None).kspace
    assert apart(whole, sum(scan(seq, p, ONE, noise_seed=None).kspace for p in parts)) < 1e-5


@pytest.mark.parametrize("t2", [0.0, -5.0, math.inf, math.nan])
def test_a_line_needs_a_t2_that_is_a_time(t2):
    with pytest.raises(ValueError, match="t2_ms"):
        fat_lines(uniform(), (FatLine("only", 1.3, 1.0, "assumption", t2),))


@pytest.mark.parametrize("device", DEVICES)
def test_a_fat_pulse_spares_the_lines_beside_water(device):
    parts = line_parts(uniform(device=device))
    scanner = replace(ONE, errors=ScannerErrors(fat_suppression=FatPulse(every_ms=70.0)))
    seq = parsed_sequence("echo_planar", matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, te_ms=30.0)
    left = {
        v.name: float(pulse_weight(seq, [p], scanner)[0, 0, 0])
        for v, p in zip(FAT_LINES, parts, strict=True)
    }
    assert abs(left["methylene"]) < 0.05 and abs(left["methyl"]) < 0.1
    assert left["olefinic"] > 0.9 and left["glycerol"] > 0.8
    # The scans take the pulse line by line.
    kw: Any = {"matrix": MATRIX, "noise_seed": None}
    got = play_lines(seq, uniform(device=device), scanner, **kw).signal
    want = sum(
        play(seq, replace(p, pd=p.pd * left[v.name]) if left[v.name] > 0 else replace(p, pd=p.pd * -left[v.name]),
             ONE, **kw).signal * math.copysign(1.0, left[v.name])
        for v, p in zip(FAT_LINES, parts, strict=True)
    )  # fmt: skip
    assert apart(got, want) < 1e-5


def test_an_ideal_suppression_takes_every_line():
    left = as_played(half(), 1.0).pd.sum()
    split = [as_played(p, 1.0).pd.sum() for p in line_parts(half())]
    assert float(sum(split)) == float(left)
    olefinic = line_parts(half())[-1]
    assert olefinic.record["fat_line"] == "olefinic" and float(olefinic.ppm.max()) > 0
    assert torch.equal(fat_cells(olefinic), half().ppm < -1)


def test_a_patient_and_a_fatty_liver():
    maps = render(pt.PatientSpec("abdomen", "fatty_liver", 1, severity=0.8), matrix=32)
    out = fat_lines(maps)
    assert out.record["pools"] == "fat_lines" and "fat_lines" in out.record
    torch.testing.assert_close(out.pd, maps.pd, rtol=1e-5, atol=1e-6)
    assert torch.equal(out.labels, maps.labels)
    scan(spin_echo(), replace_grid(out), ONE, noise_seed=None)
    with pytest.raises(ValueError, match="pools of one slice"):
        stack(out, "blur")


def replace_grid(out):
    """The 32 x 32 object of a patient on the field of view of the test sequence."""
    layers = [m if m.pd.shape == (32, 32) else shrink(m) for m in out.layers]
    return slab([replace(m, fov_mm=FOV, slice_mm=5.0) for m in layers])


def shrink(m):
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
    return replace(m, **{n: getattr(m, n)[::2, ::2].contiguous() for n in names})


def test_the_converter_comes_once():
    seq, digital = gradient_echo(5.0), replace(ONE, digitiser=Digitiser())
    out = play_lines(seq, uniform(), digital, matrix=MATRIX, noise_seed=1)
    assert out.digitised is not None


def test_the_coils_receive_the_sum_once():
    """Correlated coils, a receive filter and a late echo act on the sum of the lines as on the play of one."""
    one = (replace(FAT_LINES[0], share=0.25), replace(FAT_LINES[0], share=0.75, name="rest"))
    scanner = ScannerCondition(
        FIELD, 2, coil_seed=1, noise_covariance=((1.0, 0.4), (0.4, 1.0)),
        receive_band=ReceiveBand(filter_hz=20e3), echo=EchoError(shift=(1.0, 0.0, 0.0)),
    )  # fmt: skip
    seq = gradient_echo(5.0)
    kw: Any = {"matrix": MATRIX, "noise_seed": 7}
    got, want = play_lines(seq, half(), scanner, lines=one, **kw), play(seq, half(), scanner, **kw)
    assert apart(got.signal, want.signal) < 1e-5
    assert got.reception == want.reception


def test_refusals():
    with pytest.raises(ValueError, match="add up to 1"):
        fat_lines(uniform(), FAT_LINES[:3])
    with pytest.raises(ValueError, match="split already"):
        line_parts(line_parts(uniform())[1])
    with pytest.raises(ValueError, match=r"play\(fat_lines"):
        play_lines(spin_echo(), fat_lines(uniform()), ONE, matrix=MATRIX, noise_seed=None)
    several: Any = [uniform()]
    with pytest.raises(TypeError, match="over the slices"):
        fat_lines(several)


@NEEDS
def test_cuda_matches_the_cpu():
    seq = gradient_echo(5.0)
    kw: Any = {"matrix": MATRIX, "noise_seed": 3}
    a, b = (play_lines(seq, half(d), ONE, **kw).signal.cpu() for d in ("cpu", "cuda"))
    assert apart(b, a) < 1e-4
