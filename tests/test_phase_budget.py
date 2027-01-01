"""``phase_budget`` against ``play``: with one occupied cell a sample is one phasor, whose angle is the budget."""

import math
from dataclasses import replace

import pytest
import torch
from spectramr_io.echo_error import EchoError
from spectramr_io.patient_field import carry_b0
from spectramr_io.phase_budget import phase_budget
from spectramr_io.pulseq import SpinEchoProtocol, read_pulseq, write_spin_echo
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_maps import TissueMaps

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
MATRIX, FOV, CELL = (16, 16), (200.0, 180.0), (9, 21)


def one_cell(field_t=0.3, device="cpu"):
    """Two cells to a pixel, all empty but ``CELL``."""
    shape = (32, 32)
    pd = torch.zeros(shape, device=device)
    pd[CELL] = 1.0
    zero, one = torch.zeros_like(pd), torch.ones_like(pd)
    return TissueMaps(
        t1_ms=500 * one, t2_ms=80 * one, pd=pd, adc=zero, ppm=-3.4 * one, labels=zero.byte(), lesion=zero,
        adc_known=True, field_t=field_t, fov_mm=FOV, slice_mm=5.0, label_names=("background",),
    )  # fmt: skip


def scanner(device="cpu", **kw):
    y, x = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
    return ScannerCondition(
        0.3, 3, **{"coil_seed": 4, "b0_hz": (30 * x - 12 * y * y).to(device)} | kw
    )


def sequence(family="gradient_echo", **kw):
    options = {
        "matrix": MATRIX,
        "fov_mm": FOV,
        "slice_mm": 5.0,
        "tr_ms": 60.0,
        "te_ms": 12.0,
        "dummies": 1,
    }
    if family == "gradient_echo":
        options["flip_deg"] = 30.0
    return parsed_sequence(family, ideal_spoiling=True, **options | kw)


def worst(seq, maps, scan, picks, offset_mm=0.0):
    """Largest angle between ``play`` and the budget, at ``(readout, sample)`` of ``picks``."""
    out = play(seq, maps, scan, matrix=MATRIX, noise_seed=None, offset_mm=offset_mm)
    off = []
    for readout, sample in picks:
        b = phase_budget(
            seq, maps, scan, matrix=MATRIX, readout=readout, sample=sample, offset_mm=offset_mm
        )
        s = out.signal[:, sum(out.samples[:readout]) + sample].cpu().to(torch.complex128)
        off.append(
            (s * torch.polar(torch.ones(3).double(), -b.total[(..., *CELL)].cpu())).angle().abs()
        )
    return float(torch.stack(off).max())


PICKS = [(0, 0), (3, 15), (8, 8), (15, 2)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_every_term_of_a_gradient_echo_is_that_of_the_simulator(axis, device):
    maps = carry_b0(one_cell(device=device), 17.0)
    scan = scanner(device, concomitant=True, b0_axis=axis)
    seq = sequence()
    assert worst(seq, maps, scan, PICKS, offset_mm=70.0) < 2e-3
    b = phase_budget(seq, maps, scan, matrix=MATRIX, offset_mm=70.0)
    assert b.total.device.type == device
    terms = (b.scanner_field, b.tissue_field, b.concomitant)
    assert min(abs(float(t[CELL])) for t in terms) > 0.02


def test_a_spin_echo_refocuses_the_fields_and_not_the_receive_phase():
    seq = read_pulseq(
        write_spin_echo(
            SpinEchoProtocol(tr_ms=400.0, te_ms=40.0, matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, dwell_us=20, lines=range(16))
        ).encode(),
        ideal_spoiling=True,
    )  # fmt: skip
    assert worst(seq, one_cell(), scanner(concomitant=True), PICKS, offset_mm=70.0) < 2e-3
    b = phase_budget(seq, one_cell(), scanner(), matrix=MATRIX)
    assert abs(b.tau_s) < 2e-5
    assert abs(b.pulses) == pytest.approx(math.pi)
    assert (
        float((b.image[CELL] - b.pulses).abs()) < 0.02 < float(b.receive[(..., *CELL)].abs().max())
    )


def test_the_field_is_proportional_to_the_echo_time():
    a, b = (
        phase_budget(sequence(te_ms=t), one_cell(), scanner(), matrix=MATRIX) for t in (8.0, 16.0)
    )
    assert float(b.image[CELL] / a.image[CELL]) == pytest.approx(b.tau_s / a.tau_s)
    assert a.tau_s == pytest.approx(8e-3, abs=1e-5)
    assert float(a.scanner_field[CELL]) == pytest.approx(
        -2 * math.pi * a.tau_s * float(scanner().b0_hz[CELL])
    )


def test_what_it_leaves_out_is_refused():
    seq, maps = sequence(), one_cell()
    for bad in (
        scanner(errors=ScannerErrors(gradient_delay_us=(3.0, 0.0, 0.0))),
        scanner(echo=EchoError((5, 0, 0), phase_seed=1)),
    ):
        with pytest.raises(ValueError, match="not in it"):
            phase_budget(seq, maps, bad, matrix=MATRIX)
    with pytest.raises(ValueError, match="differs from"):
        phase_budget(seq, replace(maps, field_t=1.5), scanner(), matrix=MATRIX)
    with pytest.raises(ValueError, match="readout 16 of 16"):
        phase_budget(seq, maps, scanner(), matrix=MATRIX, readout=16)
    train = sequence("fast_spin_echo", echo_train=4, echo_spacing_ms=10.0, te_ms=20.0, tr_ms=400.0)
    with pytest.raises(ValueError, match="pulses between"):
        phase_budget(train, maps, scanner(), matrix=MATRIX)
