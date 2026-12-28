"""The readouts of the CUDA sequence engine as matrix products against the sum over the cells for
every sample, which defines them. SIMULATED data."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from spectramr_io import gpu, sequence_entries
from spectramr_io import patient_twin as pt
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import write_sequence

if not (torch.cuda.is_available() and gpu.available()):
    pytest.skip("no CUDA device", allow_module_level=True)

N, FOV = 32, (224.0, 224.0)
SCANNER = ScannerCondition(1.5, 3, coil_seed=1)
SCAN = {"matrix": (N, N), "min_amplitude": 3e-3, "noise_seed": None}
#: The largest error allowed, of the largest sample.
BOUND = 5e-7


def worst(a, b):
    return float((a - b).abs().max() / b.abs().max())


def sequence(family="balanced_ssfp", **kw):
    kw = {"tr_ms": 6.0, "flip_deg": 40.0, "dummies": 4} | kw
    return read_pulseq(
        write_sequence(family, matrix=(N, N), fov_mm=FOV, slice_mm=5.0, **kw).encode()
    )


def patient():
    return pt.render_patient(
        pt.PatientSpec("brain", "healthy", 1), matrix=N, fov_mm=FOV[0], field_t=1.5, device="cuda"
    )


def both(monkeypatch, seq, scanner, **kw):
    """The direct sum and the products."""
    fast = play(seq, patient(), scanner, **SCAN, **kw)
    again = play(seq, patient(), scanner, **SCAN, **kw)
    assert torch.equal(fast.signal, again.signal), "two plays differ"
    with monkeypatch.context() as m:
        m.setattr(sequence_entries, "_DIRECT", True)
        slow = play(seq, patient(), scanner, **SCAN, **kw)
    return slow.signal, fast.signal


def moved(seq):
    n = excitations(seq)
    shift, turn = np.zeros((n, 3)), np.zeros((n, 3))
    shift[n // 2 :, 0], turn[n // 2 :, 2] = 2.0, 3.0
    return ScannerErrors(motion=Motion(shift, turn))


CASES = {
    "plain": lambda s, b0: (SCANNER, {}),
    "off_resonance": lambda s, b0: (replace(SCANNER, b0_hz=b0, b1_scale=1 + b0 / 400), {}),
    "t2_prime": lambda s, b0: (SCANNER, {"t2_prime_ms": torch.full_like(b0, 40.0)}),
    "spread": lambda s, b0: (
        replace(SCANNER, b0_hz=b0, b0_spread_hz=torch.stack([b0.abs(), b0.abs() / 2, b0.abs()])),
        {},
    ),
    "concomitant": lambda s, b0: (replace(SCANNER, concomitant=True), {"offset_mm": 30.0}),
    "motion": lambda s, b0: (replace(SCANNER, b0_hz=b0, errors=moved(s)), {}),
    "profile": lambda s, b0: (
        replace(SCANNER, errors=ScannerErrors(slice_profile="bloch", slice_bins=5)),
        {},
    ),
    "some_readouts": lambda s, b0: (SCANNER, {"readouts": [i % 3 == 1 for i in range(N)]}),
    "no_readout": lambda s, b0: (SCANNER, {"readouts": [False] * N}),
}


@pytest.mark.parametrize("case", CASES)
def test_the_products_are_the_sum_over_the_cells(monkeypatch, case):
    seq, maps = sequence(), patient()
    y = torch.linspace(-1, 1, maps.pd.shape[0], device="cuda")[:, None]
    scanner, kw = CASES[case](seq, (40 * y * y).expand_as(maps.pd).contiguous())
    slow, fast = both(monkeypatch, seq, scanner, **kw)
    if case == "no_readout":
        assert not slow.any() and not fast.any()
        return
    assert slow.abs().max() > 0 and worst(fast, slow) < BOUND


@pytest.mark.parametrize(
    "family, kw",
    [
        ("echo_planar", {"te_ms": 30.0, "dwell_us": 10.0, "tr_ms": None, "dummies": None}),
        ("fast_spin_echo", {"tr_ms": 3000.0, "te_ms": 40.0, "echo_train": 8,
                            "echo_spacing_ms": 10.0, "flip_deg": None}),
        ("spin_echo", {"tr_ms": 500.0, "te_ms": 15.0, "dwell_us": 20.0, "flip_deg": None}),
    ],
)  # fmt: skip
def test_lines_of_both_directions_and_of_echo_trains(monkeypatch, family, kw):
    dropped = {k for k, v in kw.items() if v is None}
    base = {"tr_ms": 6.0, "flip_deg": 40.0, "dummies": 4} | kw
    text = write_sequence(
        family, matrix=(N, N), fov_mm=FOV, slice_mm=5.0,
        **{k: v for k, v in base.items() if k not in dropped},
    )  # fmt: skip
    slow, fast = both(monkeypatch, read_pulseq(text.encode()), SCANNER)
    assert slow.abs().max() > 0 and worst(fast, slow) < BOUND


@pytest.mark.parametrize("case", ["plain", "off_resonance", "motion", "concomitant", "profile"])
def test_cells_of_one_tissue_are_followed_once_with_the_same_bits(monkeypatch, case):
    seq, maps = sequence(), patient()
    y = torch.linspace(-1, 1, maps.pd.shape[0], device="cuda")[:, None]
    # In "off_resonance" the B1 map has a value per row: tissues times rows of cells to follow.
    scanner, kw = CASES[case](seq, (40 * y * y).expand_as(maps.pd).contiguous())
    found, entry = [], sequence_entries._alike
    with monkeypatch.context() as m:
        m.setattr(sequence_entries, "_alike", lambda *a: found.append(entry(*a)) or found[-1])
        once = play(seq, maps, scanner, **SCAN, **kw)
    with monkeypatch.context() as m:
        m.setattr(sequence_entries, "_alike", lambda *a: None)
        each = play(seq, maps, scanner, **SCAN, **kw)
    assert torch.equal(once.signal, each.signal) and each.signal.any()
    if case in ("motion", "concomitant"):
        assert not found
    else:
        (rep, of), n = found[0], int((maps.pd > 0).sum())
        assert len(rep) < n / 2 and len(of) == n and len(rep) == int(of.max()) + 1


def test_cells_that_all_differ_are_followed_one_by_one():
    maps = patient()
    t1 = maps.t1_ms + torch.arange(maps.t1_ms.numel(), device="cuda").view(maps.t1_ms.shape)
    at = torch.nonzero(maps.pd.flatten() > 0).flatten()
    b1 = torch.ones_like(t1)
    of = [t1, maps.t2_ms, maps.pd, maps.adc, maps.ppm, b1, b1]
    assert sequence_entries._alike(of, at) is None
    assert sequence_entries._alike(of, at[:0]) is None


def test_an_empty_object_gives_no_signal():
    maps = patient()
    out = play(sequence(), replace(maps, pd=torch.zeros_like(maps.pd)), SCANNER, **SCAN)
    assert out.signal.shape[0] == 3 and not out.signal.any()
