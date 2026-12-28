"""The closed form of a fast spin echo with motion and gradient errors, against the engine that plays every pulse."""

import dataclasses

import numpy as np
import pytest
import torch
from _pulse_helpers import N, maps, on_cuda, sequence
from spectramr_io import gpu
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_line_terms import FieldDrift
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.scanner_volume import play_volume

SCANNER = ScannerCondition(1.5, n_coils=2, coil_seed=4)
TRAIN = {"tr_ms": 600.0, "te_ms": 20.0, "echo_train": 4, "echo_spacing_ms": 10.0, "dummies": 6}


def poses(seq):
    n = excitations(seq)
    t = np.arange(n) / n
    shift = np.stack([3.0 * t, -2.0 * t**2, 0 * t], 1)
    return Motion(shift, np.stack([0 * t, 0 * t, 5.0 * t], 1))


def errors(kind, seq):
    return {
        "late": lambda: ScannerErrors(gradient_delay_us=(4.0, 2.0, 0.0)),
        "eddy": lambda: ScannerErrors(eddy=((0.01, 1.0), (0.005, 30.0))),
        "motion": lambda: ScannerErrors(motion=poses(seq)),
        "all": lambda: ScannerErrors(
            motion=poses(seq), eddy=((0.01, 1.0),), gradient_delay_us=(4.0, 0.0, 0.0)
        ),
    }[kind]()


def fine(t1=300.0, t2=60.0):
    """Two cells a pixel: no sample of a late gradient falls out of the band of the cells."""
    m = maps(t1=t1, t2=t2)
    many = {
        k: getattr(m, k).repeat_interleave(2, 0).repeat_interleave(2, 1)
        for k in ("t1_ms", "t2_ms", "pd", "adc", "ppm")
    }
    return dataclasses.replace(m, **many, oversample=2)


KW = {"matrix": (1, N, N), "slab_mm": 5.0, "noise_seed": None}


def fast(seq, scanner, m=None, **kw):
    return scan_volume(seq, [m or fine()], scanner, **KW, **kw)


def played(seq, scanner):
    return play_volume(seq, [fine()], scanner, **KW, min_amplitude=1e-3).signal


def apart(a, b):
    return float((a - b).norm() / b.norm())


def train(refocus=180.0, **kw):
    given = {**TRAIN, "refocus_deg": refocus, "ideal_spoiling": True, **kw}
    return sequence("fast_spin_echo", **given)


def shaded():
    y = torch.linspace(-1, 1, 2 * N)
    return {
        "b0_hz": 20.0 * y[:, None] + 5.0 * y,
        "b1_scale": 1.0 + 0.1 * y[:, None] * torch.ones(2 * N),
    }


@pytest.mark.parametrize(("refocus", "limit"), [(180.0, 1e-3), (120.0, 3e-3)])
@pytest.mark.parametrize("kind", ["late", "eddy", "motion", "all"])
def test_errors_and_motion_of_a_train_are_those_of_a_play(kind, refocus, limit):
    # At 120 degrees the longitudinal orders of the last repetition, which are left out, are 2e-3 here.
    seq = train(refocus)
    scanner = dataclasses.replace(SCANNER, errors=errors(kind, seq))
    want = played(seq, scanner)
    assert apart(fast(seq, scanner).signal, want) < limit
    assert apart(fast(seq, dataclasses.replace(scanner, errors=None)).signal, want) > 0.05


def test_a_moving_patient_passes_the_fields_and_coils_of_the_scanner():
    seq = train()
    scanner = dataclasses.replace(SCANNER, errors=errors("motion", seq), **shaded())
    assert apart(fast(seq, scanner).signal, played(seq, scanner)) < 5e-3


def test_a_train_that_nothing_disturbs_is_the_train_at_rest():
    """The graph of every shot against the one of the scan at rest, which are written apart."""
    seq, still = train(120.0, tr_ms=300.0), dataclasses.replace(SCANNER, **shaded())
    n = excitations(seq)
    nearly = Motion(1e-7 * np.arange(3 * n).reshape(n, 3), np.zeros((n, 3)))
    moved = dataclasses.replace(still, errors=ScannerErrors(motion=nearly))
    assert apart(fast(seq, moved).signal, fast(seq, still).signal) < 1e-3


def test_picked_lines_are_those_of_the_whole_scan():
    seq = train()
    scanner = dataclasses.replace(SCANNER, errors=errors("all", seq))
    whole = fast(seq, scanner).signal.unflatten(1, (N, N))
    some = fast(seq, scanner, lines=[1, 6, 11]).signal.unflatten(1, (3, N))
    assert apart(some, whole[:, [1, 6, 11]]) < 1e-3


@pytest.mark.parametrize(
    ("name", "way", "given"),
    [
        ("concomitant", "play_volume", {"concomitant": True}),
        ("slice_profile", "play_volume", {"errors": ScannerErrors(slice_profile="bloch")}),
        ("eddy_b0", "take it off", {"errors": ScannerErrors(eddy_b0=(("x", 1.0, 10.0),))}),
        ("field_drift", "take it off", {"errors": ScannerErrors(field_drift=FieldDrift(1.0))}),
    ],
)
def test_what_a_train_leaves_out_is_refused_by_name(name, way, given):
    with pytest.raises(ValueError, match=f"{name}.*{way}"):
        fast(train(), dataclasses.replace(SCANNER, **given))


@pytest.mark.skipif(not (gpu.available() and torch.cuda.is_available()), reason="no CUDA device")
@pytest.mark.parametrize("kind", ["eddy", "all"])
def test_a_train_on_cuda_is_that_of_the_cpu(kind):
    seq = train(120.0)
    scanner = dataclasses.replace(SCANNER, errors=errors(kind, seq))
    got = fast(seq, scanner, on_cuda(fine())).signal
    assert got.is_cuda and apart(got.cpu(), fast(seq, scanner).signal) < 1e-3
