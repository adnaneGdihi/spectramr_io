"""The new timestep families on CUDA against the host, bitwise per ``(seed, index)``.

Every case of ``masks_families_golden.npz`` is built on the device and compared with the host's
native draw of the same seed and index; the status of a rung no trajectory reaches is raised by
``gpu_status``; no call waits for the host. The tests that need a GPU skip without one; the routing
and planted-violation tests run anywhere.
"""

import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")
masks = pytest.importorskip("spectramr_io.masks")
gpu_status = pytest.importorskip("spectramr_io.gpu_status")

from test_masks_families import CASES, OWNED, SCHED, SHAPE, _id

HAVE_GPU = torch.cuda.is_available() and hasattr(native._masks, "gpu_masks_family")
needs_gpu = pytest.mark.skipif(not HAVE_GPU, reason="needs a CUDA device and a --features cuda build")
FAMILIES = {"radial": {"center_fraction": 0.04}, "multi_mask": {"center_fraction": 0.08},
            "poisson_disk": {"center_fraction": 0.04, "min_radius": 2, "max_density": 1.0}}  # fmt: skip


def same(a, b):
    return a.shape == b.shape and bool(torch.equal(a.cpu(), b.cpu()))


@needs_gpu
@pytest.mark.parametrize("c", OWNED, ids=_id)
def test_the_device_masks_are_the_hosts_per_seed_and_index(c):
    t = len(c["R"])
    steps = torch.arange(t)
    for seed, idx in ((7, 0), (0xDEADBEEF12345678, 3)):
        kw = {"seed": seed, "indices": [idx] * t, "shape": c["shape"], "dtype": torch.uint8}
        want = masks.timestep_masks(c["family"], c["params"], c["sched"], steps, **kw)
        got = masks.timestep_masks(c["family"], c["params"], c["sched"], steps.cuda(), device="cuda", **kw)
        assert got.device.type == "cuda" and same(got, want)
        gpu_status.check(torch.device("cuda"))


@needs_gpu
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_mixed_timesteps_and_indices_and_the_cascade_are_the_hosts(family):
    p = FAMILIES[family]
    steps = torch.tensor([9, 0, 4, 4, 7, 1, 2, 3])
    kw = {"seed": 5, "indices": [0, 1, 2, 3, 4, 5, 6, 7], "shape": SHAPE, "dtype": torch.uint8}
    want = masks.timestep_masks(family, p, SCHED, steps, **kw)
    assert same(masks.timestep_masks(family, p, SCHED, steps.cuda(), device="cuda", **kw), want)
    cas = masks.cascade(family, p, SCHED, seed=5, shape=SHAPE, index=2, dtype=torch.uint8)
    assert same(masks.cascade(family, p, SCHED, seed=5, shape=SHAPE, index=2, device="cuda", dtype=torch.uint8), cas)
    gpu_status.check(torch.device("cuda"))


#: Families that rank units, on planes whose sort is longer than one shared-memory chunk (2048).
RANKED = {
    "density_nested": [{"line_axis": a, "core_fraction": 0.06, "density_power": 1.6} for a in "yx"]
    + [{"core_fraction": 0.03, "density_power": 1.6}],
    "variable_density_1d": [{"line_axis": "x", "center_fraction": 0.08, "density_power": 2.0}],
    "random_cartesian": [{"core_fraction": 0.04}],
    "variable_density": [{"core_fraction": 0.04, "density_power": 2.0}],
}


@needs_gpu
@pytest.mark.parametrize("shape", [(80, 72), (128, 131)])
@pytest.mark.parametrize("family", sorted(RANKED))
def test_ranked_families_past_one_sort_chunk_are_the_hosts(family, shape):
    steps = torch.tensor([9, 0, 4, 7, 1])
    kw = {"seed": 11, "indices": [0, 1, 2, 3, 2**20], "shape": shape, "dtype": torch.uint8}
    for p in RANKED[family]:
        want = masks.timestep_masks(family, p, SCHED, steps, **kw)
        got = masks.timestep_masks(family, p, SCHED, steps.cuda(), device="cuda", **kw)
        assert same(got, want), p
    gpu_status.check(torch.device("cuda"))


def _unreachable():
    """A grid and a ladder whose last rung the radial ordering cannot reach."""
    sched = {"num_timesteps": 4, "max_acceleration": 8.0, "base_acceleration": 1.0}
    for n in range(8, 40):
        try:
            masks.cascade("radial", FAMILIES["radial"], sched, seed=0, shape=(n, n))
        except ValueError:
            return n, sched
    return None


@needs_gpu
def test_a_rung_no_trajectory_reaches_is_the_hosts_refusal_through_the_status_check():
    found = _unreachable()
    if found is None:
        pytest.skip("every small grid reaches every rung")
    n, sched = found
    dev = torch.device("cuda")
    with pytest.raises(ValueError, match="radial"):
        masks.cascade("radial", FAMILIES["radial"], sched, seed=0, shape=(n, n), device=dev)
    sched = {"num_timesteps": 10, "max_acceleration": 8.0}
    masks.timestep_masks("multi_mask", FAMILIES["multi_mask"], sched, torch.tensor([1, 10], device=dev), seed=1, indices=[0, 0], shape=SHAPE)  # fmt: skip
    with pytest.raises(ValueError, match="outside the schedule"):
        gpu_status.check(dev)


@needs_gpu
def test_the_new_device_masks_never_synchronise_the_host():
    dev = torch.device("cuda")
    steps = torch.arange(10, device=dev)
    kw = {"seed": 1, "indices": torch.zeros(10, dtype=torch.int64, device=dev), "shape": SHAPE}
    for fam, p in FAMILIES.items():
        tol = None if fam == "multi_mask" else 0.5  # its axes alternate, so its rungs do not nest
        masks.timestep_masks(fam, p, SCHED, steps, **kw)  # warm: init, NVRTC, tables
        masks.cascade(fam, p, SCHED, seed=1, shape=SHAPE, device=dev, nested_tolerance=tol)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            masks.timestep_masks(fam, p, SCHED, steps, **kw)
            masks.cascade(fam, p, SCHED, seed=1, shape=SHAPE, device=dev, nested_tolerance=tol)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        gpu_status.check(dev)


def test_a_cuda_request_for_the_owners_recorded_draws_raises_and_never_copies_to_the_host():
    if not HAVE_GPU:
        pytest.skip("needs a CUDA device")
    with pytest.raises(NotImplementedError, match="host-only"):
        masks.timestep_masks("radial", FAMILIES["radial"], SCHED, torch.tensor([0]).cuda(), seed=1, indices=[0], shape=SHAPE, draws={"ranking": [0]})  # fmt: skip


def test_planted_a_flipped_bin_is_not_the_same_mask():
    c = next(c for c in CASES if c["family"] == "poisson_disk" and "masks" in c)
    a = torch.from_numpy(c["masks"][3]).clone()
    b = a.clone()
    b[0, 0] ^= 1
    assert same(a, a.clone()) and not same(a, b)
