"""A breathing, beating patient in a 3-D scan: every readout is that of its phase. SIMULATED data."""

import dataclasses

import numpy as np
import pytest
import torch
from _error_problems import relative
from spectramr_io import patient_motion as pm
from spectramr_io.digitiser import Digitiser
from spectramr_io.patient_susceptibility import volume_b0
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.patient_volume import render_volume
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import devices

N, NZ, FOV, SLICE = 32, 4, 400.0, 6.0
SPEC = PatientSpec("heart", "healthy", 1)
SCANNER = ScannerCondition(3.0, 2, coil_seed=3, snr0=50.0)
BEATS = pm.Physiology(pm.Breathing(4.0, 0.0), pm.Heartbeat(900.0, 0.0), levels=3)
KW = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "ideal_spoiling": True}


@pytest.fixture(scope="module")
def seq():
    return read_pulseq(
        write_sequence(
            "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=NZ * SLICE, partitions=NZ,
            tr_ms=30.0, te_ms=5.0, flip_deg=15.0, dummies=300,
        ).encode()
    )  # fmt: skip


def patient(device):
    args = {"matrix": N, "fov_mm": FOV, "slices": NZ, "slice_mm": SLICE, "field_t": 3.0}
    return lambda phase: render_volume(SPEC, device=device, phase=phase, **args)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("errors", [None, ScannerErrors(gradient_delay_us=(2.0, 0.0, 0.0))])
def test_a_patient_at_rest_is_the_plain_scan_with_its_noise(seq, device, errors):
    scanner = dataclasses.replace(SCANNER, errors=errors, digitiser=Digitiser(bits=12))
    render = patient(device)
    got = pm.scan_moving_volume(seq, render, scanner, pm.Physiology(), noise_seed=9, **KW)
    want = scan_volume(seq, render((0.0, 0.0)), scanner, noise_seed=9, **KW)
    assert torch.equal(got.signal, want.signal)
    np.testing.assert_array_equal(got.k, want.k)
    np.testing.assert_array_equal(got.noise_std, want.noise_std)
    assert got.samples == want.samples and got.digitised == want.digitised


def test_every_readout_is_that_of_its_phase(seq):
    render = patient("cpu")
    got = pm.scan_moving_volume(seq, render, SCANNER, BEATS, noise_seed=None, **KW)
    events = seq.timeline()
    at = pm.phases([e.t_excitation_s for e in events], BEATS, events[0].tr_s)
    distinct, which = np.unique(at, axis=0, return_inverse=True)
    assert len(distinct) > 4
    want = torch.zeros_like(got.signal).unflatten(1, (-1, N))
    for i, phase in enumerate(distinct):
        whole = scan_volume(seq, render(tuple(phase)), SCANNER, noise_seed=None, **KW).signal
        chosen = np.flatnonzero(which.reshape(-1) == i)
        want[:, chosen] = whole.unflatten(1, (-1, N))[:, chosen]
    assert relative(got.signal, want.flatten(1)) < 1e-6
    still = scan_volume(seq, render((0.0, 0.0)), SCANNER, noise_seed=None, **KW).signal
    assert relative(still, got.signal) > 0.02


def test_the_field_of_the_gas_may_follow_the_breath(seq):
    def field(phase):
        b0 = volume_b0(
            SPEC, matrix=N, fov_mm=FOV, slices=NZ, slice_mm=SLICE, field_t=3.0, phase=phase
        )
        return dataclasses.replace(SCANNER, b0_hz=b0)

    render, args = patient("cpu"), {"noise_seed": None, **KW}
    moving = pm.scan_moving_volume(seq, render, SCANNER, BEATS, condition=field, **args)
    frozen = pm.scan_moving_volume(seq, render, field((0.0, 0.0)), BEATS, **args)
    assert relative(frozen.signal, moving.signal) > 0.02


def test_the_engine_may_image_it_and_some_lines_are_those_of_the_whole(seq):
    render = patient("cpu")
    kw = {"noise_seed": None, "matrix": KW["matrix"], "slab_mm": KW["slab_mm"]}
    slow = pm.Physiology(None, pm.Heartbeat(2500.0, 0.0), levels=2)
    lines = [70, 3, 64]
    args = {"image": play_volume, "min_amplitude": 1e-2, **kw}
    whole = pm.scan_moving_volume(seq, render, SCANNER, slow, **args)
    some = pm.scan_moving_volume(seq, render, SCANNER, slow, lines=lines, **args)
    assert torch.equal(
        some.signal.unflatten(1, (3, N)), whole.signal.unflatten(1, (-1, N))[:, lines]
    )
    np.testing.assert_array_equal(some.k.reshape(3, N, 3), whole.k.reshape(-1, N, 3)[lines])
    with pytest.raises(ValueError, match="noise"):
        pm.scan_moving_volume(seq, render, SCANNER, slow, lines=lines, **(args | {"noise_seed": 1}))
    with pytest.raises(ValueError, match="indices"):
        play_volume(seq, render((0.0, 0.0)), SCANNER, lines=[NZ * N], **kw)
