"""A play on CUDA whose lines are too many to hold for all cells at once goes through the cells in shares
(``backend/cuda/sequence/room.rs``): against the sum over the cells for every sample. SIMULATED data."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from spectramr_io import gpu, sequence_entries
from spectramr_io import patient_twin as pt
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence

if not (torch.cuda.is_available() and gpu.available()):
    pytest.skip("no CUDA device", allow_module_level=True)

#: 192 lines of 125 thousand cells are three times what the workspace holds: shares of 44 thousand.
N, FOV = 192, (240.0, 240.0)
SCANNER = ScannerCondition(3.0, 3, coil_seed=1)
#: The largest error allowed, of the largest sample; without shares it is the same.
BOUND = 5e-7


def sequence():
    return parsed_sequence("gradient_echo", ideal_spoiling=True, matrix=(N, N), fov_mm=FOV,
                           slice_mm=5.0, dwell_us=20.0, tr_ms=40, te_ms=5, flip_deg=12)  # fmt: skip


def patient():
    return pt.render_patient(
        pt.PatientSpec("hip", "healthy", 3), matrix=N, fov_mm=FOV[0], field_t=3.0, device="cuda"
    )


def moved(seq):
    n = excitations(seq)
    shift, turn = np.zeros((n, 3)), np.zeros((n, 3))
    shift[n // 2 :, 0], turn[n // 2 :, 2] = 2.0, 3.0
    return ScannerErrors(motion=Motion(shift, turn))


CASES = {
    "off_resonance": lambda s, b0: (replace(SCANNER, b0_hz=b0, b1_scale=1 + b0 / 400), {}),
    "t2_prime": lambda s, b0: (replace(SCANNER, b0_hz=b0), {"t2_prime_ms": torch.full_like(b0, 40.0)}),
    "concomitant": lambda s, b0: (replace(SCANNER, concomitant=True), {"offset_mm": 30.0}),
    "motion": lambda s, b0: (replace(SCANNER, b0_hz=b0, errors=moved(s)), {}),
    "profile": lambda s, b0: (
        replace(SCANNER, errors=ScannerErrors(slice_profile="bloch", slice_bins=3)), {},
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", CASES)
def test_the_shares_add_up_to_the_sum_over_the_cells(monkeypatch, case):
    seq, maps = sequence(), patient()
    assert int((maps.pd > 0).sum()) > 120_000
    y = torch.linspace(-1, 1, maps.pd.shape[0], device="cuda")[:, None]
    scanner, kw = CASES[case](seq, (40 * y * y).expand_as(maps.pd).contiguous())
    # The direct sum takes its time: some lines, those of the centre among them.
    some = [i % 24 == 0 for i in range(N)]
    kw = {**kw, "matrix": (N, N), "noise_seed": None, "readouts": some}
    fast = play(seq, maps, scanner, **kw).signal
    assert torch.equal(fast, play(seq, maps, scanner, **kw).signal), "two plays differ"
    with monkeypatch.context() as m:
        m.setattr(sequence_entries, "_DIRECT", True)
        slow = play(seq, maps, scanner, **kw).signal
    assert int((slow != 0).any(0).sum()) == N * N // 24
    assert float((fast - slow).abs().max() / slow.abs().max()) < BOUND
