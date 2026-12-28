"""Left-out phase encodes and several slices at a time: which lines a file plays, how it shortens a planar train,
and the images of a controlled aliasing scan. SIMULATED data."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from _family_helpers import FOV, SCANNER, N, scan, tissue, written
from _pulse_helpers import maps as slice_maps
from _twin_helpers import image
from spectramr_io.full_pulses import FullPulses
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_library import families, family_options, write_sequence
from spectramr_io.sequence_multislice import slices_of_readout
from spectramr_io.sequence_pathway import pulse_blocks, pulse_times
from spectramr_io.sequence_sampling import caipi_steps, sampled_rows

THIN = {"partial_fourier": 0.75, "acceleration": 2, "acs_lines": 4}
ROWS = [4, 6, 7, 8, 9, 10, 12, 14]
SCANS = {
    "gradient_echo": {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 25.0},
    "balanced_ssfp": {"tr_ms": 6.0, "flip_deg": 40.0},
    "fast_spin_echo": {"tr_ms": 800.0, "te_ms": 20.0, "echo_train": 4, "echo_spacing_ms": 10.0},
    "inversion_recovery": {"tr_ms": 2000.0, "te_ms": 15.0, "ti_ms": 500.0},
    "phase_contrast": {"tr_ms": 25.0, "te_ms": 8.0, "flip_deg": 25.0, "venc_cm_s": 100.0},
    "multislice_gradient_echo": {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 25.0, "slices": 1},
    "multislice_spin_echo": {"tr_ms": 500.0, "te_ms": 15.0, "slices": 1},
    "steam": {"tr_ms": 800.0, "te_ms": 30.0, "tm_ms": 50.0},
    "mprage": {"tr_ms": 1500.0, "ti_ms": 500.0, "te_ms": 4.0, "echo_spacing_ms": 9.0, "flip_deg": 8.0},
}  # fmt: skip
PLANAR = {
    "echo_planar": {"te_ms": 20.0, "dwell_us": 10.0},
    "spin_echo_planar": {"te_ms": 30.0, "dwell_us": 10.0},
    "diffusion_echo_planar": {"te_ms": 40.0, "dwell_us": 10.0, "b_value": 50.0},
    "multislice_echo_planar": {"te_ms": 20.0, "dwell_us": 10.0, "tr_ms": 100.0, "slices": 1},
}


def played_rows(text):
    code = encode(text)
    _, sampled = played_kspace(
        torch.zeros(1, len(code.k), dtype=torch.complex64), code, (N, N), FOV
    )
    assert (sampled.all(1) | ~sampled.any(1)).all()
    return code, torch.nonzero(sampled.any(1)).flatten().tolist()


def test_the_rows_are_counted_from_the_centre():
    assert sampled_rows(16) == list(range(16))
    assert sampled_rows(16, 0.75, 2, 4) == ROWS
    assert sampled_rows(16, 0.625) == list(range(6, 16))
    for step in (2, 3, 4):
        assert 32 in sampled_rows(64, 1.0, step)
    assert caipi_steps(list(range(8)), 4, 3) == [-1, 0, 1, -1, 0, 1, -1, 0]
    assert caipi_steps([0, 2, 4, 6], 4, 2, 2) == [0, -1, 0, -1]


@pytest.mark.parametrize("family", sorted(SCANS))
def test_a_family_plays_the_lines_that_are_left(family):
    code, rows = played_rows(written(family, **THIN, **SCANS[family]))
    assert rows == ROWS and code.readouts == len(ROWS)


@pytest.mark.parametrize("family", sorted(PLANAR))
def test_a_planar_train_has_fewer_lines_and_an_earlier_echo(family):
    code, rows = played_rows(
        written(family, partial_fourier=0.75, acceleration=2, **PLANAR[family])
    )
    assert rows == list(range(4, N, 2))
    assert code.te_ms == pytest.approx(PLANAR[family]["te_ms"], abs=0.02)
    short = {**PLANAR[family], "te_ms": 7.0}
    if family in ("echo_planar", "multislice_echo_planar"):
        with pytest.raises(ValueError, match="te_ms"):
            written(family, **short)
        assert (
            played_rows(written(family, partial_fourier=0.75, acceleration=2, **short))[1] == rows
        )
    with pytest.raises(ValueError, match="acs_lines"):
        written(family, acceleration=2, acs_lines=4, **PLANAR[family])


def test_options_are_offered_where_they_are_served_and_refused_elsewhere():
    serving = {f for f in families() if "acceleration" in family_options(f)}
    assert set(SCANS) | set(PLANAR) <= serving
    assert not serving & {
        "spin_echo",
        "radial",
        "spiral",
        "ultrashort_echo",
        "zero_echo",
        "fingerprinting",
    }
    for options, match in (
        ({"partial_fourier": 0.5}, "partial_fourier"),
        ({"partial_fourier": 0.51}, "no line before"),
        ({"acceleration": 0}, "acceleration"),
        ({"acceleration": 2.0}, "acceleration"),
        ({"acs_lines": 4}, "acs_lines"),
        ({"acceleration": 2, "acs_lines": 10, "partial_fourier": 0.6}, "acs_lines"),
    ):
        with pytest.raises(ValueError, match=match):
            written("gradient_echo", **SCANS["gradient_echo"], **options)


BANDS: dict[str, dict[str, Any]] = {
    "multislice_gradient_echo": {"tr_ms": 54.0, "te_ms": 6.0, "flip_deg": 20.0, "dummies": 1},
    "multislice_spin_echo": {"tr_ms": 402.0, "te_ms": 20.0, "dummies": 0},
    "multislice_echo_planar": {"tr_ms": 180.0, "te_ms": 20.0, "dwell_us": 10.0, "dummies": 0},
}


@pytest.mark.parametrize("family", sorted(BANDS))
def test_one_excitation_serves_several_slices(family):
    options = {"slices": 6, "gap_mm": 5.0, **BANDS[family]}
    one, two = written(family, **options), written(family, bands=2, **options)
    excitations = [sum(use == "e" for _, use in pulse_times(t)) for t in (one, two)]
    assert excitations[0] == 2 * excitations[1]
    # 5 mm slices every 10 mm: groups 0 + 3, 2 + 5, 1 + 4 about z = -10, 10, 0, by the frequency of the pulse.
    hz = [float(row[9]) for _, _, row in pulse_blocks(two) if row[11] == "e"][:3]
    np.testing.assert_allclose(
        np.array(hz) / (4 / (2e-3 * 5e-3)) * 1e3, [-10.0, 10.0, 0.0], atol=1e-9
    )
    assert slices_of_readout(6, "interleaved", 4, bands=2) == [(0, 3), (2, 5), (1, 4), (0, 3)]


@pytest.mark.parametrize("family", ["multislice_gradient_echo", "multislice_echo_planar"])
def test_caipi_moves_the_second_slice_by_half_the_field_of_view(family):
    options: dict[str, Any] = {
        **BANDS[family],
        "slices": 2,
        "gap_mm": 15.0,
        "bands": 2,
        "caipi_shift": 2,
        "dummies": 0,
    }
    text = write_sequence(family, matrix=(N, N), fov_mm=(160.0, 160.0), slice_mm=5.0, **options)
    code = encode(text)
    # Slices at -10 and 10 mm in a stack from -13 to 13 mm; each holds a spot of its own.
    empty, spots = slice_maps(slice_mm=2.0), []
    empty.pd[:] = 0.0
    for row, column in ((6, 5), (6, 10)):
        spot = slice_maps(slice_mm=2.0)
        spot.pd[:] = 0.0
        spot.pd[row, column] = 1.0
        spots.append(spot)

    def seen(low, high):
        layers = [low, low, *[empty] * 9, high, high]
        out = play_volume(
            code.sequence, layers, replace(SCANNER, field_t=1.5), matrix=(1, N, N), slab_mm=26.0, noise_seed=None,
            pulses=FullPulses(),
        )  # fmt: skip
        return abs(image(played_kspace(out.signal, code, (N, N), (160.0, 160.0))[0][0].numpy()))

    both, low, high = seen(*spots), seen(spots[0], empty), seen(empty, spots[1])
    at = {np.unravel_index(low.argmax(), low.shape), np.unravel_index(high.argmax(), high.shape)}
    assert at == {(6, 5), (14, 10)}  # the lower slice stays
    for one in (low, high):
        assert np.sort(one.ravel())[-2] < 0.2 * one.max()  # and neither leaves a ghost
    assert both[tuple(zip(*at, strict=True))].min() > 0.5 * both.max()


def test_band_refusals():
    options = {"slices": 6, "gap_mm": 5.0, **BANDS["multislice_gradient_echo"]}
    for more, match in (
        ({"bands": 4}, "divide"),
        ({"bands": 6, "gap_mm": 0.0}, "bands"),
        ({"caipi_shift": 2}, "caipi_shift"),
        ({"bands": 2, "caipi_shift": 0}, "caipi_shift"),
    ):
        with pytest.raises(ValueError, match=match):
            written("multislice_gradient_echo", **{**options, **more})


def test_a_thinned_scan_holds_the_lines_of_the_full_one():
    maps = tissue()
    maps.pd[10:20, 8:20] = 0.2
    options = {"tr_ms": 20.0, "te_ms": 5.0, "flip_deg": 10.0, "dummies": 60}
    full, signal = scan("gradient_echo", maps, ideal=True, **options)
    want = played_kspace(signal, full, (N, N), FOV)[0][0]
    thin, signal = scan("gradient_echo", maps, ideal=True, **options, **THIN)
    got, sampled = played_kspace(signal, thin, (N, N), FOV)
    torch.testing.assert_close(
        got[0][sampled], want[sampled], atol=8e-3 * float(want.abs().max()), rtol=0
    )
