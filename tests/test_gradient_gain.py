"""Gradients off in their gain, a drifting field in ``scan`` and a scanner through a session. SIMULATED data."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _twin_helpers import sequence, uniform_maps
from spectramr_io.gradient_gain import scaled_sequence
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.scanner_closed import scan_flows, scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_line_terms import FieldDrift
from spectramr_io.scanner_session import SessionDrift, session
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume, slab_layout
from test_scanner_closed import NZ, SLICE, N, layers, volume_gre

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
BASE = ScannerCondition(3.0, 2, coil_seed=2)
GAIN = (-0.04, 0.06, 0.03)
OFF = replace(BASE, errors=ScannerErrors(gradient_scale_error=GAIN))


def _cell(maps, at, on):
    """``maps`` empty but for one cell, without diffusion."""
    maps.pd = torch.zeros_like(maps.pd)
    maps.adc = torch.zeros_like(maps.adc)
    if on:
        maps.pd[at] = 1.0
    return maps


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("engine", ["scan", "play", "scan_volume", "play_volume"])
def test_a_cell_turns_by_the_error_times_k_and_its_place(engine, device):
    """The signal of a cell at r is that of right gradients times exp(-2 pi i e k r)."""
    at = (9, 22)
    x, y = (float(v[at]) for v in positions((32, 32), (16, 16), (224.0, 224.0))[:2])
    if "volume" in engine:
        seq, run = volume_gre(), {"scan_volume": scan_volume, "play_volume": play_volume}[engine]
        stack = [_cell(m, at, i == 3) for i, m in enumerate(layers(device))]
        kw = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None}
        z = slab_layout(seq, stack, BASE, kw["matrix"], kw["slab_mm"], 0.0)[3][3]
        right, wrong = (run(seq, stack, s, **kw) for s in (BASE, OFF))
    else:
        seq, z = sequence(ny=16, nx=16), 0.0
        maps = uniform_maps(16, 16)
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            setattr(maps, name, getattr(maps, name).to(device))
        maps = _cell(maps, at, True)
        kw = {"matrix": (16, 16)} if engine == "play" else {}
        run = play if engine == "play" else scan
        right, wrong = (run(seq, maps, s, noise_seed=None, **kw) for s in (BASE, OFF))
    assert wrong.gradient_gain == tuple(1 + e for e in GAIN) and right.gradient_gain is None
    if engine == "scan":
        assert torch.equal(right.line_index, wrong.line_index)
        k = np.array([e.k for e in seq.timeline()]).reshape(-1, 3)
        a, b = (np.asarray(s.kspace.cpu()).reshape(2, -1) for s in (right, wrong))
    else:
        k = right.k
        np.testing.assert_allclose(wrong.k, k, atol=1e-6 * np.abs(k).max())
        np.testing.assert_allclose(
            wrong.k_played, k * (1 + np.array(GAIN)), atol=1e-6 * np.abs(k).max()
        )
        a, b = (np.asarray(s.signal.cpu()) for s in (right, wrong))
    want = a * np.exp(-2j * np.pi * (k * np.array(GAIN)) @ (np.array([x, y, z]) * 1e-3))
    if "volume" in engine:
        # A layer is not a point: it dephases across its thickness.
        across = k[:, 2] * SLICE * 1e-3
        want = want * np.sinc(across * (1 + GAIN[2])) / np.sinc(across)
    assert np.abs(b - want).max() < 2e-3 * np.abs(a).max()
    assert np.abs(b - a).max() > 0.1 * np.abs(a).max()


def test_the_played_sequence_is_scaled_and_the_file_is_not():
    seq = sequence()
    more = scaled_sequence(seq, (2.0, 1.0, 1.0))
    assert more.gradient_gain == (2.0, 1.0, 1.0) and seq.gradient_gain == (1.0, 1.0, 1.0)
    a, b = (np.array([e.k for e in s.timeline()]) for s in (seq, more))
    np.testing.assert_allclose(b, a * [2.0, 1.0, 1.0], atol=1e-9)
    assert scaled_sequence(more, (0.5, 1.0, 1.0)).gradient_gain == (1.0, 1.0, 1.0)
    assert scaled_sequence(seq, (1.0, 1.0, 1.0)) is seq


@pytest.mark.parametrize("device", DEVICES)
def test_a_drift_gives_each_line_of_a_scan_the_field_of_its_time(device):
    seq, maps = sequence(ny=8, nx=8), uniform_maps(8, 8)
    maps.pd[2:5, 3:12] = 0.2
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    drift = FieldDrift(200.0, ((300.0, 0.5),))
    got = scan(seq, maps, replace(BASE, errors=ScannerErrors(field_drift=drift)), noise_seed=None)
    starts = np.array([e.t_excitation_s for e in seq.timeline()])
    field = drift.at(starts - 0.0)
    assert np.ptp(field) > 300
    for i in (0, 3, 7):
        want = scan(seq, maps, replace(BASE, b0_hz=float(field[i])), noise_seed=None).kspace[:, i]
        assert float((got.kspace[:, i] - want).abs().max()) < 1e-3 * float(got.kspace.abs().max())


def test_a_session_drifts_by_the_hour_and_walks_as_the_root_of_it():
    scanner, times = replace(BASE, field_t=0.05), (0.0, 1.0, 4.0)
    steady, record = session(scanner, times, SessionDrift(-100.0, gain_per_hour=(0.01, 0, 0)))
    np.testing.assert_allclose(
        [s.b0_hz for s in steady], np.array(times) * -100e-6 * GAMMA_HZ_PER_T * 0.05
    )
    assert steady[0] is scanner and record["field_ppm"] == [0.0, -100.0, -400.0]
    np.testing.assert_allclose(steady[2].errors.gradient_scale_error, (0.04, 0, 0))
    already = replace(scanner, errors=ScannerErrors(gradient_scale_error=(0.1, 0, 0)))
    both = session(already, [1.0], SessionDrift(gain_per_hour=(0.01, 0, 0)))[0][0]
    assert both.errors.gradient_scale_error[0] == pytest.approx(1.1 * 1.01 - 1)
    walks = np.array(
        [
            session(scanner, times, SessionDrift(ppm_walk=50.0, seed=s))[1]["field_ppm"]
            for s in range(800)
        ]
    )
    np.testing.assert_allclose(walks.std(0), [0.0, 50.0, 100.0], rtol=0.08)
    at_low = session(scanner, [2.0], SessionDrift(5.0))[0][0]
    seen = scan(sequence(), uniform_maps(8, 8, field_t=0.05), at_low, noise_seed=None)
    assert float(seen.kspace.abs().max()) > 0


def test_what_is_no_gain_and_no_session_is_refused():
    with pytest.raises(ValueError, match="gradient_scale_error"):
        ScannerErrors(gradient_scale_error=(0.0, 0.7, 0.0))
    with pytest.raises(ValueError, match="gradient_scale_error: served by"):
        scan_flows(
            volume_gre(), layers(), OFF, [None], [None], matrix=(NZ, N, N), slab_mm=NZ * SLICE
        )
    with pytest.raises(ValueError, match="method must be 'auto'"):
        scan(sequence(), uniform_maps(8, 8), OFF, noise_seed=None, method="fft")
    with pytest.raises(ValueError, match="positive"):
        sequence().native.scaled([0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="needs a seed"):
        SessionDrift(ppm_walk=1.0)
    with pytest.raises(ValueError, match="must rise"):
        session(BASE, [2.0, 1.0], SessionDrift())
