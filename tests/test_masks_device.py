"""The device masks against the host, bitwise, with no host copy.

Every case of ``masks_t_golden.npz`` (the owners' families, five ladders, two shapes) is built on
the device from ``(seed, index)`` and compared with the host's native draw of the same seed and
index, partial_fourier and learned_pattern included (their owner parity is excluded, the device
equals the host). The cascade, its nesting, the status of data the host raises on, and the budget
are compared the same way. A CUDA sync-debug run shows no call waits for the host. The tests that
need a GPU skip without one; the planted violations at the end run anywhere.
"""

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")
masks = pytest.importorskip("spectramr_io.masks")
masks_device = pytest.importorskip("spectramr_io.masks._family")
gpu_status = pytest.importorskip("spectramr_io.gpu_status")

from test_masks_t import CASES

HAVE_GPU = torch.cuda.is_available() and hasattr(native._masks, "gpu_masks_family")
needs_gpu = pytest.mark.skipif(not HAVE_GPU, reason="needs a CUDA device and a --features cuda build")


def _id(c):
    return f"{c['family']}-{c['sched']['acceleration_schedule']}-{c['masks'].shape[1:]}"


def _params(c, tmp_path):
    p = dict(c["params"])
    if str(c["family"]) == "learned_pattern" and "pattern_path" not in p:
        np.save(tmp_path / "pat.npy", (np.arange(35).reshape(5, 7) % 3 == 0).astype(np.float32))
        p["pattern_path"] = str(tmp_path / "pat.npy")
    return p


def same(a, b):
    """Bitwise equality of two mask tensors, whatever their device."""
    return a.shape == b.shape and bool(torch.equal(a.cpu(), b.cpu()))


@needs_gpu
@pytest.mark.parametrize("c", CASES, ids=_id)
def test_the_device_masks_are_the_hosts_per_seed_and_index(c, tmp_path):
    t = len(c["R"])
    shape = tuple(c["masks"].shape[1:])
    steps = torch.arange(t) % t
    for seed, idx in ((7, 0), (0xDEADBEEF12345678, 3)):
        kw = {"seed": seed, "indices": [idx] * t, "shape": shape, "dtype": torch.uint8}
        p = _params(c, tmp_path)
        want = masks.timestep_masks(str(c["family"]), p, c["sched"], steps, **kw)
        got = masks.timestep_masks(str(c["family"]), p, c["sched"], steps.cuda(), device="cuda", **kw)
        assert got.device.type == "cuda" and same(got, want)
        gpu_status.check(torch.device("cuda"))


@needs_gpu
def test_mixed_timesteps_and_indices_are_the_hosts():
    c = next(c for c in CASES if str(c["family"]) == "uniform_cartesian")
    steps, idx = [9, 0, 4, 4, 1], [5, 5, 2**31, 7, 0]
    kw = {"seed": 3, "indices": idx, "shape": (33, 40), "dtype": torch.uint8}
    want = masks.timestep_masks("uniform_cartesian", c["params"], c["sched"], steps, **kw)
    got = masks.timestep_masks("uniform_cartesian", c["params"], c["sched"], steps, device="cuda", **kw)
    assert same(got, want)


NEST_SCHED = {"num_timesteps": 10, "max_acceleration": 16.0, "min_center_fraction": 0.02}
NEST_PARAMS = {"center_fraction": 0.1, "line_axis": "x"}


@needs_gpu
def test_the_cascade_and_its_nesting_are_the_hosts():
    kw = {"seed": 2, "shape": (33, 40), "dtype": torch.uint8}
    for tol in (None, 1e-6):
        want = masks.cascade("uniform_cartesian", NEST_PARAMS, NEST_SCHED, nested_tolerance=tol, **kw)
        got = masks.cascade("uniform_cartesian", NEST_PARAMS, NEST_SCHED, device="cuda", nested_tolerance=tol, **kw)
        assert same(got, want)
        gpu_status.check(torch.device("cuda"))


@needs_gpu
def test_a_collapsed_nesting_and_a_bad_timestep_are_raised_by_the_status_check():
    dev = torch.device("cuda")
    masks.cascade("uniform_cartesian", NEST_PARAMS, NEST_SCHED, seed=2, shape=(33, 40), device=dev, nested_tolerance=1.0)
    with pytest.raises(ValueError, match="collapsed"):
        gpu_status.check(dev)
    masks.timestep_masks("nested", {"core_fraction": 0.03}, NEST_SCHED, torch.tensor([1, 10], device=dev), seed=1, indices=[0, 0], shape=(33, 40))
    with pytest.raises(ValueError, match="outside the schedule"):
        gpu_status.check(dev)


@needs_gpu
def test_the_device_masks_never_synchronise_the_host():
    dev = torch.device("cuda")
    sch = {"num_timesteps": 10, "max_acceleration": 8.0}
    steps = torch.arange(10, device=dev)
    kw = {"seed": 1, "indices": torch.zeros(10, dtype=torch.int64, device=dev), "shape": (33, 40)}
    for fam, p in (("nested", {"core_fraction": 0.03}), ("variable_density", {"core_fraction": 0.03, "density_power": 2.0})):
        masks.timestep_masks(fam, p, sch, steps, **kw)  # warm: init, NVRTC, tables
        masks.cascade(fam, p, sch, seed=1, shape=(33, 40), device=dev, nested_tolerance=0.5)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            masks.timestep_masks(fam, p, sch, steps, **kw)
            masks.cascade(fam, p, sch, seed=1, shape=(33, 40), device=dev, nested_tolerance=0.5)
        finally:
            torch.cuda.set_sync_debug_mode("default")


def _cascade(t, n, seed):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=g)
    c = torch.zeros(t, n, dtype=torch.bool)
    for r in range(t):
        c[r, order[: n - r * (n // t)]] = True
    return c


@needs_gpu
@pytest.mark.parametrize("strict", [False, True])
def test_the_device_budget_is_the_hosts(strict):
    t, n, b = 5, 37, 6
    cas = _cascade(t, n, 1)
    g = torch.Generator().manual_seed(2)
    acq = torch.rand(b, n, generator=g) < 0.7
    steps = torch.randint(0, t, (b,), generator=g)
    host = masks.rank_lines(cas, strict=strict)
    dev = masks.rank_lines(cas.cuda(), strict=strict)
    assert all(same(d, h) for d, h in zip(dev, host, strict=True))
    nacq = acq.sum(1)
    assert same(masks.acquired_budget(host[1].cuda(), nacq.cuda(), n, strict=strict), masks.acquired_budget(host[1], nacq, n, strict=strict))
    want = masks.budget_lines(host, steps, acq, strict=strict)
    assert same(masks.budget_lines(dev, steps.cuda(), acq.cuda(), strict=strict), want)
    draws, core = torch.rand(b, n, generator=g) < 0.5, torch.rand(n, generator=g) < 0.1
    shuffle = torch.stack([torch.randperm(n, generator=g) for _ in range(b)])
    bud = torch.randint(1, n, (b,), generator=g)
    want = masks.dynamic_lines(draws, acq, core, shuffle, bud)
    got = masks.dynamic_lines(*(x.cuda() for x in (draws, acq, core, shuffle, bud)))
    assert same(got, want)
    planes = _cascade(4, 42, 3).view(4, 6, 7)
    assert all(same(d, h) for d, h in zip(masks.rank_bins(planes.cuda(), strict=strict), masks.rank_bins(planes, strict=strict), strict=True))


@needs_gpu
def test_what_has_no_device_path_raises_and_never_copies_to_the_host():
    with pytest.raises(NotImplementedError, match="host value"):
        masks.core_budget_defect(2, torch.tensor([8, 4]).cuda(), 8, 8, strict=False)
    with pytest.raises(NotImplementedError, match="host-only"):
        masks.timestep_masks("nested", {"core_fraction": 0.03}, {"num_timesteps": 4, "max_acceleration": 4.0}, torch.tensor([0]).cuda(), seed=1, indices=[0], shape=(8, 8), draws={"perm": np.arange(64)})


def test_cuda_is_a_backend_not_a_raise():
    if HAVE_GPU:
        assert masks.backend("cuda", op="timestep") == "cuda"
    assert masks.backend(torch.zeros(1), op="budget") == "cpu"
    with pytest.raises(ValueError, match="no timestep-mask backend"):
        masks.backend("meta", op="timestep")


def test_the_status_text_names_the_op_and_the_data():
    text = masks_device.message("masks:family", 1, "item 3", (12.0, 10.0), ())
    assert "masks:family" in text and "item 3" in text and "12" in text and "[0, 10)" in text
    nested = masks_device.message("masks:family", 4, "item 2", (0.25, 0.5), ({"nested_tolerance": 0.9},))
    assert "nested_tolerance=0.9" in nested and "0.2500" in nested
    assert set(masks_device.REASONS) == {"masks:family", "masks:budget"}


def test_planted_a_flipped_bin_is_not_the_same_mask():
    a = torch.zeros(2, 1, 4, 4, dtype=torch.uint8)
    b = a.clone()
    assert same(a, b)
    b[1, 0, 2, 3] = 1
    assert not same(a, b), "the bitwise comparison cannot see one bin"


def test_planted_a_recorded_state_that_replays_the_nesting_text_is_distinct():
    # the two statuses a cascade can fold must read differently, or a collapse hides as a bad step
    a = masks_device.message("masks:family", 4, "item 0", (0.1, 0.2), ({"nested_tolerance": 0.5},))
    b = masks_device.message("masks:family", 1, "item 0", (11.0, 10.0), ())
    assert a != b and "collapsed" in a and "collapsed" not in b


class _Landed:
    def synchronize(self):
        pass

    def query(self):
        return True

    def record(self, stream=None):
        pass


def test_an_index_less_cuda_device_is_its_current_ordinal_at_the_entry(monkeypatch):
    # an index-less "cuda" must resolve to the tensors' "cuda:0", or every device mask raises
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(masks, "_masks", lambda: type("M", (), {"gpu_masks_family": None})())
    from spectramr_io import gpu as _gpu

    monkeypatch.setattr(_gpu, "init", lambda: None)
    seen = []

    def spy(x, dev, name):
        seen.append(dev)
        raise LookupError("stop before any allocation")

    monkeypatch.setattr(masks_device, "_dev_ints", spy)
    for device in ("cuda", torch.device("cuda"), torch.device("cuda", 0)):
        with pytest.raises(LookupError):
            masks.timestep_masks("nested", {}, {}, [0], seed=0, indices=[0], shape=(4, 4), device=device)
    assert seen == [torch.device("cuda", 0)] * 3
    assert masks.resolve("cuda", torch.device("cuda", 0), op="timestep") == torch.device("cuda", 0)


def test_the_status_check_of_an_index_less_cuda_device_reads_its_ordinals_record(monkeypatch):
    from collections import OrderedDict

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(gpu_status, "_OPS", ["masks:family"])
    monkeypatch.setattr(gpu_status, "_CALLS", OrderedDict({7: ((), (), "input")}))
    host = torch.zeros(2 * gpu_status._HALF, dtype=torch.int32)
    host[:5] = torch.tensor([1, 1, 0, 1, 7], dtype=torch.int32)
    monkeypatch.setattr(gpu_status, "_BUF", {(torch.device("cuda", 0), 0): (host.clone(), host, _Landed(), None)})
    with pytest.raises(ValueError, match="outside the schedule"):
        gpu_status.check(torch.device("cuda"))
