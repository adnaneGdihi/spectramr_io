"""The rows that span the others: ``skeleton`` in single precision, by deflation, and in double, by
the sizes alone."""

import pytest
import torch
from spectramr_io.scanner_factor import skeleton

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _rows(rank, device):
    g = torch.Generator().manual_seed(0)
    a, b = (torch.randn(n, rank, dtype=torch.complex128, generator=g) for n in (300, 60))
    return (a * 0.3 ** torch.arange(rank) @ b.mT).to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_both_precisions_pick_rows_that_span_the_others(device):
    rows, picked = _rows(12, device), {}
    for dtype in (torch.complex64, torch.complex128):
        at, error = skeleton(rows.to(dtype), 1e-3, 40)
        basis, _ = torch.linalg.qr(rows[at].mH)
        left = float((rows - rows @ basis @ basis.mH).norm() / rows.norm())
        assert left < 1e-3 and abs(left - error) < 1e-5
        picked[dtype] = at.tolist()
    assert picked[torch.complex64] == picked[torch.complex128]


@pytest.mark.parametrize("device", DEVICES)
def test_the_rank_and_the_limit_end_the_search(device):
    rows = _rows(3, device)
    at, error = skeleton(rows, 1e-6, 40)
    assert len(at) == 3 and error < 1e-6
    at, error = skeleton(rows, 1e-6, 2)
    assert len(at) == 2 and error > 1e-6
