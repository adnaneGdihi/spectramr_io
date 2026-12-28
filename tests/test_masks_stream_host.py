"""The k-t and SLE-budget stream draws on the host, and their device twins.

The host serves the same ``(seed, index)`` draws as the device (bitwise, compared on a GPU) and the
owner's invariants (exact budget, the centre box, ``allowed``) and distribution (the per-position
frequency against the owner's torch draws). A 1-D ``(ky,)`` k-t grid has no second axis in its
density, which a ``(n, 1)`` grid does. The GPU comparisons skip without a GPU.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
dev = pytest.importorskip("spectramr_io.masks")

HAVE_GPU = torch.cuda.is_available() and hasattr(native._native._masks, "gpu_kt_mask")
needs_gpu = pytest.mark.skipif(not HAVE_GPU, reason="needs a CUDA device and a --features cuda build")


def _kt(grid, frames=4, seed=9, **kw):
    return dev.kt_batch(grid, 6.0, 0.1, 0.35, frames, seed=seed, start=5, device="cpu", **kw)


@pytest.mark.parametrize("grid", [(32, 32), (33, 17), (48,)])
def test_cpu_kt_masks_hold_the_budget_and_the_centre_and_repeat(grid):
    m = _kt(grid)
    n = int(np.prod(grid))
    assert m.shape == (4, *grid) and m.dtype == torch.float32 and m.device.type == "cpu"
    assert m.flatten(1).sum(1).tolist() == [round(n / 6)] * 4
    assert torch.equal(m, _kt(grid))
    assert not torch.equal(m, _kt(grid, seed=10))
    assert not torch.equal(m[0], m[1])
    if grid == (32, 32):  # round(32 * 0.1) = 3 lines on each axis, starting at 16 - 1
        assert bool((m[:, 15:18, 15:18] == 1.0).all())


def test_a_bool_dtype_is_the_owners_and_a_line_grid_is_the_one_column_grid():
    b = _kt((48,), dtype=torch.bool)
    assert b.dtype == torch.bool and b.shape == (4, 48)
    column = _kt((48, 1))
    assert column.shape == (4, 48, 1) and torch.equal(column.reshape(4, 48), _kt((48,)))


def test_kt_refuses_what_the_owner_refuses():
    with pytest.raises(ValueError, match="acceleration must be >= 1"):
        dev.kt_batch((16, 16), 0.5, 0.1, 0.3, 2, seed=1, device="cpu")
    with pytest.raises(ValueError, match="centre box"):
        dev.kt_batch((16, 16), 8.0, 0.9, 0.3, 2, seed=1, device="cpu")
    with pytest.raises(ValueError, match="grid must be"):
        dev.kt_batch((4, 4, 4), 2.0, 0.1, 0.3, 2, seed=1, device="cpu")


def test_the_line_density_is_the_owners_per_position():
    # Per-line sampling rate of the retired ``kt_sampling.kt_variable_density_mask``, 3000 frames.
    owner = torch.tensor([0.002, 0.002, 0.009, 0.012, 0.022, 0.031, 0.045, 0.072, 0.086, 0.121, 0.160, 0.217, 0.255, 0.310, 0.375, 0.403, 0.435, 0.440, 1.000, 1.000, 1.000, 1.000, 0.461, 0.432, 0.406, 0.359, 0.316, 0.248, 0.201, 0.177, 0.126, 0.088, 0.072, 0.045, 0.028, 0.018, 0.010, 0.007, 0.005, 0.002])  # fmt: skip
    ours = dev.kt_batch((40,), 4.0, 0.1, 0.3, 3000, seed=3, device="cpu", dtype=torch.bool)
    assert float((ours.float().mean(0) - owner).abs().max()) < 0.05


def test_cpu_sle_budget_is_exact_inside_allowed_deterministic_and_reports_a_bad_budget():
    seeds = torch.tensor([11, 12345, 77], dtype=torch.int64)
    n = torch.tensor([60, 60, 30], dtype=torch.int64)
    allowed = torch.ones(3, 16, 16, dtype=torch.uint8)
    allowed[2, :, 8:] = 0
    m, shots, st = dev.sle_budget_batch((16, 16), n, seeds, allowed)
    assert m.flatten(1).sum(1).tolist() == [60, 60, 30] and not st.any()
    assert not (m[2] & ~allowed[2].bool()).any() and (shots > 0).all()
    m2, shots2, _ = dev.sle_budget_batch((16, 16), n, seeds, allowed)
    assert torch.equal(m, m2) and torch.equal(shots, shots2) and not torch.equal(m[0], m[1])
    over = torch.zeros(3, 16, 16, dtype=torch.uint8)
    with pytest.raises(ValueError, match="exceeds the allowed bins"):
        dev.sle_budget_batch((16, 16), n, seeds, over)
    _, _, st = dev.sle_budget_batch((16, 16), n, seeds, over, check=False)
    assert st.tolist() == [1, 1, 1]


#: How often each bin was kept over ``OWNER_MASKS`` masks of the retired torch-only
#: ``build_sle_budget_mask`` (kappa 2, 40 points of 16 x 16, generator seed 0).
OWNER_MASKS = 1000
SLE_OWNER_COUNTS = [
    [312, 165, 136, 133, 125, 108, 122, 114, 116, 125, 113, 134, 139, 190, 158, 234],
    [105, 97, 101, 99, 101, 73, 76, 90, 86, 97, 95, 82, 101, 94, 65, 36],
    [202, 145, 141, 146, 137, 144, 120, 130, 122, 138, 149, 130, 141, 127, 103, 106],
    [202, 152, 141, 150, 139, 133, 149, 153, 153, 151, 163, 164, 185, 154, 103, 77],
    [194, 166, 195, 168, 179, 188, 199, 199, 188, 195, 180, 183, 184, 183, 126, 98],
    [207, 180, 210, 199, 219, 206, 230, 218, 227, 216, 225, 222, 219, 188, 137, 80],
    [221, 191, 211, 232, 252, 227, 267, 244, 249, 244, 267, 263, 242, 198, 162, 71],
    [209, 227, 234, 271, 261, 265, 250, 249, 260, 273, 260, 244, 222, 228, 154, 92],
    [223, 198, 229, 247, 235, 231, 245, 252, 273, 239, 243, 239, 235, 211, 174, 96],
    [226, 183, 211, 220, 218, 215, 211, 218, 243, 206, 228, 225, 225, 187, 151, 70],
    [203, 182, 200, 201, 184, 188, 162, 182, 191, 185, 170, 186, 173, 179, 135, 103],
    [199, 170, 174, 156, 161, 164, 152, 134, 153, 154, 127, 155, 156, 150, 135, 85],
    [193, 146, 155, 157, 145, 135, 127, 105, 119, 112, 120, 129, 141, 126, 119, 102],
    [98, 109, 104, 100, 95, 69, 96, 89, 81, 94, 85, 84, 97, 108, 87, 34],
    [116, 113, 87, 81, 60, 70, 65, 61, 66, 71, 73, 83, 101, 99, 87, 46],
    [262, 89, 77, 60, 61, 57, 63, 46, 66, 69, 68, 87, 82, 109, 103, 185],
]


def test_a_cpu_sle_batch_is_the_same_at_any_thread_split_and_the_owners_density():
    b = 120
    seeds = torch.arange(b, dtype=torch.int64) + 1000
    n = torch.full((b,), 40, dtype=torch.int64)
    ours = dev.sle_budget_batch((16, 16), n, seeds)[0]
    assert torch.equal(ours[:7], dev.sle_budget_batch((16, 16), n[:7], seeds[:7])[0])
    a, c = ours.float().sum(0), torch.tensor(SLE_OWNER_COUNTS).float()
    scale = (OWNER_MASKS / b) ** 0.5  # two-sample statistic for unequal sample sizes
    keep = (a + c) > 0
    dof = int(keep.sum())
    chi2 = float((((a * scale - c / scale) ** 2) / (a + c).clamp(min=1))[keep].sum())
    assert chi2 < dof + 6 * np.sqrt(2 * dof), (chi2, dof)


def test_a_cpu_tensor_never_reaches_the_device_and_a_mixed_call_raises():
    with pytest.raises(ValueError, match="mix devices"):
        dev.resolve(torch.device("cpu"), torch.device("meta"), op="kt")


@needs_gpu
@pytest.mark.parametrize("grid", [(32, 32), (33, 17), (48,)])
def test_the_device_kt_mask_is_the_hosts_bitwise(grid):
    want = _kt(grid)
    got = dev.kt_batch(grid, 6.0, 0.1, 0.35, 4, seed=9, start=5, device="cuda")
    assert got.is_cuda and torch.equal(got.cpu(), want)


@needs_gpu
def test_the_device_sle_budget_is_the_hosts_bitwise():
    seeds = torch.tensor([11, 12345, 77, 5], dtype=torch.int64)
    n = torch.tensor([60, 60, 30, 100], dtype=torch.int64)
    want = dev.sle_budget_batch((16, 16), n, seeds)
    got = dev.sle_budget_batch((16, 16), n.cuda(), seeds.cuda())
    assert all(torch.equal(g.cpu(), w) for g, w in zip(got, want, strict=True))


def test_planted_a_wrong_seed_and_a_wrong_line_seed_are_seen():
    assert not torch.equal(_kt((32, 32)), _kt((32, 32), seed=8))
    assert not torch.equal(_kt((48,)), _kt((48,), seed=10))
