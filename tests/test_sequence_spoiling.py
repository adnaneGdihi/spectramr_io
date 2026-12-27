"""A sequence read with ``ideal_spoiling``: the transverse magnetisation left at an excitation is
gone, and nothing else is. SIMULATED data."""

import numpy as np
import pytest
import torch
from _twin_helpers import Maps, protocol
from spectramr_io.pulseq import read_pulseq, write_spin_echo
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.sequence_encoding import encode

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 8


def patient(device="cpu"):
    """Fluid of long T2 in brain."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 2 * N)] * 2, indexing="ij")
    fluid = (x - 0.2) ** 2 + (y + 0.1) ** 2 < 0.09
    of = lambda a, b: torch.where(fluid, a, b).to(device)  # noqa: E731
    body = (x**2 + (y / 1.2) ** 2).sqrt() < 0.8
    none = torch.zeros(2 * N, 2 * N, device=device)
    pd = of(1.0, 0.7) * body.to(device)
    return Maps(of(4500.0, 900.0), of(2200.0, 80.0), pd, none, none)


def text(tr, *, spoilers=False, crushers=False, dummies=2):
    """A spin echo. ``spoilers`` or ``crushers`` differ in every repetition by whole turns across
    the slice, so that nothing they dephase is ever refocused by a later one."""
    file = write_spin_echo(protocol(N, N, tr_ms=float(tr), te_ms=20.0, dummies=dummies))
    if not (spoilers or crushers):
        return file.encode()
    head, rest = file[: file.index("[SIGNATURE]")].split("[BLOCKS]\n")
    blocks, rest = rest.split("\n\n", 1)
    between, traps = rest.split("[TRAP]\n")
    traps, after = traps.split("\n\n", 1)
    blocks = [row.split() for row in blocks.splitlines()]
    table = {row.split()[0]: row.split() for row in traps.splitlines()}
    pulses = [i for i, row in enumerate(blocks) if row[2] != "0"]
    draw = np.random.default_rng(0)
    for start, refocus, end in zip(
        pulses[::2], pulses[1::2], [*pulses[2::2], len(blocks)], strict=True
    ):
        on_z = [i for i in range(start, end) if blocks[i][5] != "0"]
        at = on_z.index(refocus)
        turns = int(draw.integers(20, 4000))
        changed = [(on_z[-1], 8)] if spoilers else [(on_z[at - 1], 4), (on_z[at + 1], 4)]
        for i, was in changed:
            row = list(table[blocks[i][5]])
            row[:2] = [str(len(table) + 1), repr(float(row[1]) * turns / was)]
            table[row[0]] = row
            blocks[i][5] = row[0]
    rows = lambda v: "\n".join(" ".join(row) for row in v)  # noqa: E731
    file = f"{head}[BLOCKS]\n{rows(blocks)}\n\n{between}[TRAP]\n{rows(table.values())}\n\n{after}"
    return file.encode()


def errors_of(name, seq):
    n = excitations(seq)
    shift, turn = np.zeros((n, 3)), np.zeros((n, 3))
    shift[n // 2 :, :2], turn[n // 2 :, 2] = (3.0, -2.0), 4.0
    return {
        "none": None,
        "delay": ScannerErrors(gradient_delay_us=(4.0, -3.0, 0.0)),
        "motion": ScannerErrors(motion=Motion(shift, turn)),
    }[name]


def played(data, b1=1.0, errors="none", device="cpu", ideal=False, **kw):
    seq = read_pulseq(data, ideal_spoiling=ideal)
    scanner = ScannerCondition(
        3.0, 1, coil_seed=None, b0_hz=10.0, b1_scale=b1, errors=errors_of(errors, seq)
    )
    return play(seq, patient(device), scanner, matrix=(N, N), noise_seed=None, **kw)


def relative(got, want):
    return float((got - want).norm() / want.norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["cells", "tissues"])
@pytest.mark.parametrize("errors", ["none", "delay", "motion"])
@pytest.mark.parametrize("b1", [0.8, 1.2])
def test_it_is_a_play_whose_spoilers_are_never_refocused(b1, errors, method, device):
    """The echoes that an imperfect refocusing pulse stores along z stay in both."""
    want = played(text(2000, spoilers=True), b1, errors, device).signal
    got = played(text(2000), b1, errors, device, ideal=True, method=method)
    assert got.states < 100 and got.signal.device.type == device
    assert relative(got.signal, want) < 3e-4
    assert relative(played(text(2000), b1, errors, device).signal, want) > 1e-2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tr", [200, 2000])
def test_without_errors_it_is_the_closed_form(tr, device):
    """At any B1 only once the crushers differ: equal ones refocus, a repetition later, what the
    pulse left along z, and the closed form leaves that echo out."""
    maps, clean = patient(device), text(tr, dummies=8)

    def off(b1, data):
        scanner = ScannerCondition(3.0, 1, coil_seed=None, b0_hz=10.0, b1_scale=b1)
        want = scan(read_pulseq(clean), maps, scanner, noise_seed=None, method="direct").kspace
        got = played(data, b1, device=device, ideal=True).signal.reshape(want.shape)
        turn = torch.vdot(got.flatten(), want.flatten())
        return relative(got * (turn / turn.abs()), want)

    varied = text(tr, crushers=True, dummies=8)
    assert off(1.0, clean) < 5e-5
    assert max(off(0.8, varied), off(1.2, varied)) < 5e-5
    assert off(0.8, clean) > 5e-3


def test_a_short_tr_of_fluid_is_played_only_with_it():
    with pytest.raises(ValueError, match="more than 4096; raise min_amplitude, or read the file"):
        played(text(200, dummies=16))
    assert played(text(200, dummies=16), ideal=True).states < 100


def test_it_is_off_unless_asked_and_kept_with_the_sequence():
    data = text(4000)
    seq = read_pulseq(data)
    assert seq.ideal_spoiling is False and encode(data).sequence.ideal_spoiling is False
    assert encode(data, ideal_spoiling=True).sequence.ideal_spoiling is True
    assert read_pulseq(data, ideal_spoiling=True) != seq
    with pytest.raises(TypeError, match="ideal_spoiling must be a bool"):
        read_pulseq(data, ideal_spoiling=1)
