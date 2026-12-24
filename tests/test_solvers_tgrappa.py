"""TGRAPPA (Breuer et al., Magn Reson Med 53:981 (2005)): ``solver:grappa`` on interleaved frames, its
kernels fitted on ``spectramr_io.solvers.temporal_calibration``, against a float64 NumPy fit."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import lattice, moving
from _solver_problems import peak, rel, rss
from spectramr_io import gpu, solvers
from test_solvers_kspace import reference

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
E, H, W = 6, 48, 40


def series(accel=2, noise=0.0):
    """``(kspace, mask, full)`` of a moving disc, every ``accel``-th line and no centre block."""
    clean = moving(E, H, W, noise=0)
    truth, maps = clean[3], clean[2]
    full = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(maps * truth[:, None], dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    ).to(torch.complex64)
    g = torch.Generator().manual_seed(1)
    full = full + noise * torch.randn(full.shape, dtype=full.dtype, generator=g)
    mask = lattice(E, W, accel, 0, H)
    return (full * mask[:, None]).contiguous(), mask, full.contiguous()


def test_the_calibration_is_the_mean_of_the_frames_that_sampled():
    k, mask, _ = series(accel=3, noise=0.01)
    y, m = k.numpy().astype(np.complex128), mask.numpy()
    mean = solvers.temporal_calibration(k, mask)
    want = (y * m[:, None]).sum(0) / m.sum(0)
    assert mean.shape == (1, 4, H, W) and mean.is_contiguous()
    assert np.abs(mean[0].numpy() - want).max() <= 1e-6 * np.abs(want).max()
    slide = solvers.temporal_calibration(k, mask, window=3, size=(20, 15))
    assert slide.shape == (E, 4, 20, 15)
    cut = (slice(None), slice(H // 2 - 10, H // 2 + 10), slice(W // 2 - 7, W // 2 + 8))
    for f in range(E):
        a = min(max(f - 1, 0), E - 3)
        want = (y[a : a + 3] * m[a : a + 3, None]).sum(0) / m[a : a + 3].sum(0)
        assert np.abs(slide[f].numpy() - want[cut]).max() <= 1e-6 * np.abs(want).max()
    batch = solvers.temporal_calibration(torch.stack([k, 2 * k]), mask)
    assert batch.shape == (2, 1, 4, H, W) and torch.equal(batch[1], 2 * mean)
    # What an unsampled entry holds does not count.
    assert torch.equal(solvers.temporal_calibration(k + 9 * (1 - mask[:, None]), mask), mean)
    for kw, what in [
        ({"window": 2}, "measured by no frame"),
        ({"window": 7}, "window must be in 1 to 6"),
        ({"size": (H + 1, 4)}, "size must fit"),
    ]:
        with pytest.raises(ValueError, match=what):
            solvers.temporal_calibration(k, mask, **kw)


@pytest.mark.parametrize("window", [None, 4])
def test_interleaved_frames_are_the_numpy_fit_on_the_mean(window):
    k, mask, full = series(accel=2, noise=0.002)
    cal = solvers.temporal_calibration(k, mask, window=window)
    r = solvers.solve("grappa", k, mask=mask, arrays={"calibration": cal})
    x, worst = r.outputs["kspace"], 0.0
    for f in range(E):
        c = cal[f if window else 0].numpy()
        ref, _ = reference(k[f].numpy(), mask[f].numpy(), None, (5, 5), 0.01, c)
        holes = mask[f] == 0
        worst = max(worst, rel(x[f][:, holes], torch.from_numpy(ref)[:, holes]))
    truth = rss(full)
    zero, got = rel(rss(k), truth), rel(rss(x), truth)
    print(
        f"tgrappa window={window}: {worst:.2e} against numpy; RSS {got:.4f}, zero-filled {zero:.4f}"
    )
    assert worst < 1e-5
    assert got < 0.25 * zero
    assert torch.equal(x[mask[:, None].expand(x.shape) > 0], k[mask[:, None].expand(k.shape) > 0])
    assert r.info["quality"]["calibration_equations_per_unknown"]["ok"]


def test_a_frame_alone_and_in_the_series_agree_and_without_calibration_it_is_refused():
    k, mask, _ = series(accel=2, noise=0.002)
    cal = solvers.temporal_calibration(k, mask)
    x = solvers.solve("grappa", k, mask=mask, arrays={"calibration": cal}).outputs["kspace"]
    for f in range(E):
        one = solvers.solve("grappa", k[f], mask=mask[f], arrays={"calibration": cal[0]})
        assert torch.equal(one.outputs["kspace"], x[f])
    with pytest.raises(ValueError, match="grappa"):
        solvers.solve("grappa", k, mask=mask)
    with pytest.raises(ValueError, match="2 coils"):
        solvers.solve("grappa", k, mask=mask, arrays={"calibration": cal[:, :2].contiguous()})
    with pytest.raises(ValueError, match="smaller than the window"):
        small = solvers.temporal_calibration(k, mask, size=(4, W))
        solvers.solve("grappa", k, mask=mask, arrays={"calibration": small})


@CUDA
@pytest.mark.parametrize("window", [None, 4])
def test_cuda_agrees_with_the_host(window):
    k, mask, _ = series(accel=2, noise=0.002)
    k = k * torch.logspace(-3, 3, E)[:, None, None, None]
    host_cal = solvers.temporal_calibration(k, mask, window=window)
    cal = solvers.temporal_calibration(k.cuda(), mask.cuda(), window=window)
    assert cal.is_cuda and peak(cal.cpu(), host_cal) <= 1e-6
    a = solvers.solve("grappa", k, mask=mask, arrays={"calibration": host_cal})
    b = solvers.solve("grappa", k.cuda(), mask=mask.cuda(), arrays={"calibration": host_cal.cuda()})
    errs = [peak(q.cpu(), p) for q, p in zip(b.outputs["kspace"], a.outputs["kspace"], strict=True)]
    print(f"tgrappa window={window}: max |cuda - cpu| / peak = {max(errs):.2e}")
    assert max(errs) <= 1e-4 and a.status() == b.status()
