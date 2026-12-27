"""Many states of one slice played together against each played by itself."""

from dataclasses import replace

import pytest
import torch
from _error_problems import relative
from spectramr_io.patient_twin import PatientSpec, render_patient, render_phases
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_states import play_states
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import devices

N, FOV = 48, 384.0
PHASES = [(0.0, 0.0), (0.0, 1.0), (0.6, 0.4), (1.0, 0.0)]
SPEC = PatientSpec("heart", "healthy", 3)
SCANNER = ScannerCondition(1.5, 3, coil_seed=3, snr0=50.0)


@pytest.fixture(scope="module")
def seq():
    return read_pulseq(
        write_sequence(
            "balanced_ssfp", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=6.0,
            flip_deg=50.0, dummies=10,
        ).encode()
    )  # fmt: skip


def phases(device):
    return render_phases(SPEC, PHASES, matrix=N, fov_mm=FOV, field_t=1.5, device=device)


@pytest.mark.parametrize("device", devices())
def test_the_phases_rendered_together_are_those_rendered_apart(device):
    for phase, got in zip(PHASES, phases(device), strict=True):
        want = render_patient(SPEC, matrix=N, fov_mm=FOV, field_t=1.5, device=device, phase=phase)
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion"):
            assert torch.equal(getattr(got, name), getattr(want, name)), name
        assert got.record == want.record


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "errors",
    [
        None,
        ScannerErrors(gradient_delay_us=(1.0, 0.0, 0.0)),
        ScannerErrors(slice_profile="bloch", slice_bins=5),
        ScannerErrors(eddy=((0.01, 2.0),)),
    ],
)
def test_states_together_are_the_cells_of_each(seq, device, errors):
    """The first against the engine of the cells, the others against their own play by tissue."""
    if errors is not None and errors.eddy and device == "cpu":
        pytest.skip("an eddy current bends the lines: minutes on a CPU")
    maps, scanner = phases(device), replace(SCANNER, errors=errors)
    kw = {"matrix": (N, N)}
    got = play_states(seq, maps, scanner, **kw)
    assert got.signal.shape == (len(PHASES), 3, N * N)
    for i, (signal, one) in enumerate(zip(got.signal, maps, strict=True)):
        # The engine of the cells has no room for the states of this eddy current.
        method = "cells" if i == 0 and not (errors and errors.eddy) else "tissues"
        want = play(seq, one, scanner, noise_seed=None, method=method, **kw).signal
        assert relative(signal.cpu(), want.cpu()) < 5e-4


def test_the_engine_of_the_cells_plays_them_one_by_one(seq):
    maps, kw = phases("cpu")[:2], {"matrix": (N, N)}
    slow = play_states(seq, maps, SCANNER, method="cells", **kw).signal
    assert torch.equal(slow[1], play(seq, maps[1], SCANNER, noise_seed=None, **kw).signal)


def test_only_the_readouts_asked_for_are_played(seq):
    taken = [i % 3 == 1 for i in range(N)]
    maps = phases("cpu")[:2]
    some = play_states(seq, maps, SCANNER, matrix=(N, N), readouts=taken).signal
    whole = play_states(seq, maps, SCANNER, matrix=(N, N)).signal
    some, whole = (s.unflatten(-1, (N, N)) for s in (some, whole))
    assert not some[:, :, ::3].any()
    assert relative(some[:, :, 1::3], whole[:, :, 1::3]) < 5e-4


def test_what_states_cannot_share_is_refused(seq):
    maps = phases("cpu")[:2]
    kw = {"matrix": (N, N)}
    with pytest.raises(ValueError, match="flow"):
        play_states(seq, [replace(maps[0], flow=object())], SCANNER, **kw)
    with pytest.raises(ValueError, match="share"):
        play_states(seq, [maps[0], replace(maps[1], slice_mm=5.0)], SCANNER, **kw)
    with pytest.raises(ValueError, match="needs a state"):
        play_states(seq, [], SCANNER, **kw)
