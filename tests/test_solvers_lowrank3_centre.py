"""``loraks`` takes ``-k`` about each item's k-space peak, not about the grid's centre."""

import pytest
import torch
from _loraks_reference import smooth_phase
from _solver_problems import fft2c, rel
from spectramr_io import solvers
from test_solvers_lowrank3 import DEVICES

N, OFFSET = 48, (8, -3)


def rss(k):
    return fft2c(k, inverse=True).abs().square().sum(-3).sqrt()


def echo():
    """``(kspace, mask)`` of smooth-phase coils, partial Fourier with a centre block of columns."""
    k = torch.from_numpy(smooth_phase(N)).to(torch.complex64)
    mask = (torch.arange(N) >= N // 2 - 8).float().expand(N, N).contiguous()
    return k, mask


@pytest.mark.parametrize("device", DEVICES)
def test_loraks_reconstructs_an_off_centre_echo_like_a_centred_one(device):
    k, mask = echo()
    kw = {"rank": 45, "kernel": 5, "max_iter": 60}
    centred = solvers.solve("loraks", k[None].to(device), mask=mask.to(device), **kw)
    off = solvers.solve(
        "loraks",
        k.roll(OFFSET, (-2, -1))[None].to(device),
        mask=mask.roll(OFFSET, (-2, -1)).to(device),
        **kw,
    )
    a, b = (rss(r.outputs["kspace"][0].cpu()) for r in (centred, off))
    zero = rel(rss(k * mask), rss(k))
    print(f"centred {rel(a, rss(k)):.3e} off {rel(b, rss(k)):.3e} zero-filled {zero:.3e}")
    assert rel(a, rss(k)) < 0.3 * zero
    assert rel(b, a) < 0.1 * zero
    for r, (row, column) in [(centred, (0, 0)), (off, OFFSET)]:
        assert float(r.info["mirror_centre_row"]) == N // 2 + row
        assert float(r.info["mirror_centre_column"]) == N // 2 + column


@pytest.mark.parametrize("device", DEVICES)
def test_loraks_takes_a_calibrationless_mask_with_a_measured_centre_only(device):
    k, _ = echo()
    g = torch.Generator().manual_seed(0)
    mask = (torch.rand(N, N, generator=g) < 0.5).float()
    mask[N // 2 - 1 : N // 2 + 2, N // 2 - 1 : N // 2 + 2] = 1
    kw = {"rank": 45, "kernel": 5, "max_iter": 2}
    r = solvers.solve("loraks", k[None].to(device), mask=mask.to(device), **kw)
    assert float(r.info["mirror_centre_row"]) == N // 2
    mask[N // 2 - 1, N // 2 - 1] = 0
    with pytest.raises(ValueError, match="loraks: item 0.*neighbour that is not measured"):
        solvers.solve("loraks", k[None].to(device), mask=mask.to(device), **kw)


@pytest.mark.parametrize("device", DEVICES)
def test_loraks_refuses_a_tied_peak_and_reports_a_blank_item(device):
    k, _ = echo()
    kw = {"mask": torch.ones(N, N, device=device), "rank": 45, "kernel": 5, "max_iter": 2}
    tied = k.clone()
    tied[:, 10, 12] = tied[:, N // 2, N // 2] = 100.0
    with pytest.raises(ValueError, match="loraks: item 0.*several samples hold the largest"):
        solvers.solve("loraks", tied[None].to(device), **kw)
    r = solvers.solve("loraks", torch.stack([k, 0 * k]).to(device), **kw)
    assert r.status() == ["max_iter", "no_signal"]
