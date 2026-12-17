"""Poisson-disc, SLE-budget and k-t masks on CUDA against the host, bitwise per (seed, index).

Every device test skips without a GPU or a CUDA build. The routing tests run anywhere: a CUDA
request never falls back to the host, a mixed-device call raises, and planted violations show the
comparisons can fail.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
dev = pytest.importorskip("spectramr_io.masks")

GPU = pytest.mark.skipif(
    not (torch.cuda.is_available() and hasattr(native._native._masks, "gpu_poisson_masks")),
    reason="needs a CUDA device and a --features cuda build",
)


def _grids(h=48, w=40, edge=4, centre=8):
    sup = torch.zeros(h, w, dtype=torch.uint8)
    sup[:, edge : w - edge] = 1
    cal = torch.zeros_like(sup)
    cal[h // 2 - centre // 2 : h // 2 + centre // 2, w // 2 - centre // 2 : w // 2 + centre // 2] = 1
    return sup * 1, cal * sup


def test_backend_picks_cpu_and_refuses_a_mixed_or_unknown_device():
    assert dev.backend(torch.zeros(2), op="poisson") == "cpu"
    with pytest.raises(ValueError, match="no Poisson-mask backend"):
        dev.backend(torch.zeros(2, device="meta"), op="poisson")


def test_a_cpu_poisson_call_runs_the_host_and_a_planted_wrong_seed_differs():
    sup, cal = _grids()
    a, _, st = dev.poisson_batch(sup, cal, 400, 2.0, 3, seed=5)
    b, _, _ = dev.poisson_batch(sup, cal, 400, 2.0, 3, seed=5)
    c, _, _ = dev.poisson_batch(sup, cal, 400, 2.0, 3, seed=6)
    assert st is None and torch.equal(a, b) and not torch.equal(a, c)


def test_the_cpu_only_ops_name_themselves():
    with pytest.raises(NotImplementedError, match="CUDA tensor"):
        dev.sle_budget_batch((8, 8), torch.tensor([3]), torch.tensor([1]))


@GPU
def test_cuda_poisson_is_the_hosts_bitwise_in_trim_and_topup():
    for h, w, edge, centre, count, radius in [
        (48, 40, 4, 8, 400, 2.0),
        (48, 40, 4, 8, 900, 6.0),
        (33, 27, 2, 5, 300, 0.0),
    ]:
        sup, cal = _grids(h, w, edge, centre)
        for seed, first in [(7, 0), (2**64 - 1, 5), (0xDEADBEEF12345678, 1 << 33)]:
            want, wt, _ = dev.poisson_batch(sup, cal, count, radius, 4, seed, first)
            got, gt, _ = dev.poisson_batch(sup.cuda(), cal.cuda(), count, radius, 4, seed, first)
            assert got.is_cuda and torch.equal(got.cpu(), want), (h, w, count, seed)
            assert torch.equal(gt.cpu(), wt)


@GPU
def test_cuda_poisson_radius_is_the_hosts_bisection():
    sup, cal = _grids()
    allowed = (sup.bool() & ~cal.bool()).to(torch.uint8)
    want = dev.bisect_radius(allowed, 300)
    got = dev.bisect_radius(allowed.cuda(), 300)
    assert got.is_cuda and got.cpu().item() == want.item()


@GPU
def test_cuda_poisson_refuses_what_the_host_refuses():
    sup, cal = _grids(16, 16, 2, 4)
    with pytest.raises(ValueError, match="fills the bin budget"):
        dev.poisson_batch(sup.cuda(), cal.cuda(), 4, 1.0, 1, 1)
    with pytest.raises(ValueError, match="exceeds the supported bins"):
        dev.poisson_batch(sup.cuda(), cal.cuda(), 10_000, 1.0, 1, 1)
    bad = cal.clone()
    bad[0, 0] = 1
    with pytest.raises(ValueError, match="inside support"):
        dev.poisson_batch(sup.cuda(), bad.cuda(), 100, 1.0, 1, 1)


@GPU
def test_cuda_sle_budget_is_exact_deterministic_and_reports_a_bad_budget():
    seeds = torch.tensor([11, 12345], dtype=torch.int64).cuda()
    n = torch.tensor([60, 60], dtype=torch.int64).cuda()
    m, shots, st = dev.sle_budget_batch((16, 16), n, seeds)
    assert m.is_cuda and m.flatten(1).sum(1).tolist() == [60, 60] and not st.any()
    m2, shots2, _ = dev.sle_budget_batch((16, 16), n, seeds)
    assert torch.equal(m, m2) and torch.equal(shots, shots2) and not torch.equal(m[0], m[1])
    allowed = torch.zeros(2, 16, 16, dtype=torch.uint8).cuda()
    with pytest.raises(ValueError, match="exceeds the allowed bins"):
        dev.sle_budget_batch((16, 16), n, seeds, allowed)


@GPU
def test_cuda_kt_masks_hold_the_budget_and_the_centre_and_repeat():
    m = dev.kt_batch((32, 32), 6.0, 0.1, 0.35, 4, seed=9, start=5)
    assert m.is_cuda and m.flatten(1).sum(1).tolist() == [round(1024 / 6)] * 4
    assert torch.equal(m, dev.kt_batch((32, 32), 6.0, 0.1, 0.35, 4, seed=9, start=5))
    assert not torch.equal(m, dev.kt_batch((32, 32), 6.0, 0.1, 0.35, 4, seed=10, start=5))
    assert np.all(m[:, 15:18, 15:18].cpu().numpy() == 1.0)
