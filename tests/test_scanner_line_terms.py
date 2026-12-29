"""Eddy currents across the axes and in the static field, and field drift. SIMULATED data."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from _error_problems import FOV, blob_maps
from _twin_helpers import sequence, uniform_maps
from spectramr_io import _native
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_line_terms import FieldDrift, _lag_moments
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from test_scanner_closed import NZ, SLICE, N, devices, layers, volume_gre

HEAD = ScannerCondition(3.0, 2, coil_seed=3)
GRID = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None}


def _run(errors, seq=None, scanner=HEAD, device="cpu", **kw):
    seq = volume_gre() if seq is None else seq
    return scan_volume(seq, layers(device), replace(scanner, errors=errors), **{**GRID, **kw})


def _relative(a, b):
    return float((a - b).norm() / b.norm())


def test_terms_of_size_0_change_no_bit():
    zero = ScannerErrors(
        eddy_cross=(("x", "y", 0.0, 1.0),), eddy_b0=(("z", 0.0, 5.0),), field_drift=FieldDrift(0.0, ((0.0, 3.0),)),
    )  # fmt: skip
    assert zero.beyond_scan() == []
    assert torch.equal(_run(zero).signal, _run(None).signal)


def test_the_lag_of_a_lobe_decays_as_its_exponential():
    """After a z lobe of moment k that has ended, the moment of its lag falls to 0 with the time
    constant, once the part that was there at the pulse is taken off."""
    seq, tau = volume_gre(), 2e-3
    got = _lag_moments(seq, HEAD, [0.0] * 3, tau)
    row = _native.sequence_lines(seq.native, 3.0, [0.0] * 3, [], True)
    k = float(row["q"][0, 0, 2])
    assert abs(k) > 1
    lag = _native.sequence_lags(seq.native, [0.0] * 3, [tau])[1]
    t = np.asarray(_native.sequence_periods(seq.native, 3.0)[1][0]["t_s"])
    own = got[0, :, 2] - lag[int(row["period"][0])][0, 2] * tau * (1 - np.exp(-t / tau))
    assert np.all(np.sign(own) == np.sign(k))
    np.testing.assert_allclose(own[1:] / own[:-1], np.exp(-np.diff(t) / tau), rtol=2e-4)


@pytest.mark.parametrize("device", devices())
def test_a_cross_term_moves_k_on_the_other_axis(device):
    cross = _run(ScannerErrors(eddy_cross=(("x", "y", 0.02, 1.5),)), device=device)
    lag = _lag_moments(volume_gre(), HEAD, [0.0] * 3, 1.5e-3)[:, :, 0]
    # A point off the centre shows the shift of ky as a phase.
    maps = layers(device)
    j, i = 21, 13
    for m in maps:
        point = torch.zeros_like(m.pd)
        point[j, i] = 1.0
        m.pd = point
    flat = replace(HEAD, coil_seed=None)
    plain = scan_volume(volume_gre(), maps, flat, **GRID).signal[0]
    moved = scan_volume(
        volume_gre(),
        maps,
        replace(flat, errors=ScannerErrors(eddy_cross=(("x", "y", 0.02, 1.5),))),
        **GRID,
    ).signal[0]
    y = ((j + 0.5) / 2 - N // 2 - 0.5) / N * FOV
    phase = np.exp(-2j * np.pi * (-0.02 * lag.ravel()) * y)
    keep = plain.abs() > 1e-3 * plain.abs().max()
    ratio = (moved[keep] / plain[keep]).cpu().numpy()
    np.testing.assert_allclose(ratio, phase[keep.cpu().numpy()], atol=2e-3)
    assert _relative(cross.signal, _run(None, device=device).signal) > 1e-3


def test_the_b0_term_is_a_phase_common_to_all_cells():
    got, plain = _run(ScannerErrors(eddy_b0=(("x", 30.0, 1.5),))).signal, _run(None).signal
    lag = _lag_moments(volume_gre(), HEAD, [0.0] * 3, 1.5e-3)[:, :, 0].ravel()
    want = plain.numpy() * np.exp(-2j * np.pi * 0.03 * lag)
    assert np.abs(got.numpy() - want).max() < 1e-3 * np.abs(want).max()
    assert _relative(got, plain) > 1e-2


@pytest.mark.parametrize("device", devices())
def test_a_drift_equals_a_scan_line_by_line_at_the_frequency_of_its_time(device):
    seq, drift = volume_gre(), FieldDrift(8.0, ((20.0, 1.0),))
    got = _run(ScannerErrors(field_drift=drift), device=device).signal.unflatten(1, (-1, N))
    times, _ = _native.sequence_lags(seq.native, [0.0] * 3, [1.0])
    for line in (0, 7, NZ * N - 1):
        hz = float(drift.at(times[line + 1]))  # one dummy repetition leads
        one = _run(None, scanner=replace(HEAD, b0_hz=hz), device=device).signal.unflatten(
            1, (-1, N)
        )
        assert _relative(got[:, line], one[:, line]) < 1e-3
    assert drift.at(1e9) == pytest.approx(8e9 + 20)


def test_a_drift_refocuses_at_the_centre_of_a_spin_echo():
    seq, drift = sequence(ny=N, nx=N), FieldDrift(5.0)
    maps, grid = [uniform_maps(N, N)], {"matrix": (1, N, N), "slab_mm": 5.0, "noise_seed": None}
    flat = replace(HEAD, coil_seed=None)
    drifting = replace(flat, errors=ScannerErrors(field_drift=drift, eddy_b0=(("x", 0.0, 1.0),)))
    got, plain = (
        scan_volume(seq, maps, s, **grid).signal.unflatten(1, (N, N)) for s in (drifting, flat)
    )
    # One line every 4 s, 20 us a sample; the net dephasing is 0 at sample N / 2.
    line, tau = np.arange(N), (np.arange(N) - N // 2) * 20e-6
    dummies = len(_native.sequence_lags(seq.native, [0.0] * 3, [1.0])[0]) // 2 - N
    hz = 5.0 * 4.0 * (line + dummies)
    want = plain[0].numpy() * np.exp(-2j * np.pi * hz[:, None] * tau)
    assert np.abs(got[0].numpy() - want).max() < 1e-4 * np.abs(want).max()
    with pytest.raises(ValueError, match="spin echo"):
        crossed = replace(flat, errors=ScannerErrors(eddy_b0=(("x", 1.0, 1.0),)))
        scan_volume(seq, maps, crossed, **grid)


def test_scans_that_leave_them_out_refuse_by_name():
    maps = blob_maps(N)
    drifting = replace(HEAD, errors=ScannerErrors(field_drift=FieldDrift(1.0)))
    with pytest.raises(ValueError, match="field_drift: served by scan_volume"):
        play(volume_gre(), maps, drifting, matrix=(N, N), noise_seed=None)
    # scan serves the drift (test_gradient_gain) and refuses the others, alone or beside it.
    for more, name in (({"eddy_cross": (("x", "y", 0.02, 1.5),)}, "eddy_cross"), ({"eddy_b0": (("x", 0.1, 1.0),)}, "eddy_b0")):
        for drift in (None, FieldDrift(1.0)):
            errors = replace(ScannerErrors(field_drift=drift), **more)
            with pytest.raises(ValueError, match=f"{name}.*: served by scan_volume, not"):
                scan(volume_gre(), maps, replace(HEAD, errors=errors), noise_seed=None)
    bads: tuple[dict[str, Any], ...] = (
        {"eddy_cross": (("x", "x", 0.1, 1.0),)}, {"eddy_cross": (("x", "y", 2.0, 1.0),)},
        {"eddy_b0": (("w", 0.1, 1.0),)}, {"eddy_b0": (("x", 0.1, -1.0),)},
    )  # fmt: skip
    for bad in bads:
        with pytest.raises(ValueError, match="eddy_"):
            ScannerErrors(**bad)
    with pytest.raises(ValueError, match="tau_s > 0"):
        FieldDrift(0.0, ((1.0, 0.0),))
    wrong: Any = 3.0
    with pytest.raises(TypeError, match="FieldDrift"):
        ScannerErrors(field_drift=wrong)
    with pytest.raises(ValueError, match="concomitant"):
        _run(
            ScannerErrors(eddy_cross=(("x", "y", 0.02, 1.5),)),
            scanner=replace(HEAD, concomitant=True),
        )
