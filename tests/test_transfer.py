"""Batch buffers and their transfer: the native collate's uninitialised / pinned stack, and
``spectramr_io.transfer`` (alias-preserving pin, device move, prefetcher). Bytes only: every
result is bitwise its input, and a group of keys over one storage stays one storage."""

from __future__ import annotations

import pytest
import torch

io = pytest.importorskip("spectramr_io")
from spectramr_io import transfer  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning and H2D need CUDA")

DTYPES = [torch.float32, torch.complex64, torch.float64, torch.int64, torch.bool, torch.bfloat16]


def _samples(dtype, n=3, shape=(2, 5, 7)):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(n, *shape, generator=g, dtype=torch.float64)
    if dtype is torch.bool:
        return list(x > 0)
    if dtype.is_complex:
        return list(torch.complex(x, -x).to(dtype))
    return list((x * 100).to(dtype))


def _storages(batch) -> int:
    return len(transfer.device_storages(batch))


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_unpinned_stack_is_torch_stack_bitwise_and_64_byte_aligned(dtype):
    items = _samples(dtype)
    got = io.plane_stack(items)
    assert got.dtype == dtype and torch.equal(got, torch.stack(items))
    assert got.data_ptr() % 64 == 0 and not got.is_pinned()
    assert got.untyped_storage().nbytes() == got.numel() * got.element_size()


def test_an_empty_stack_is_empty():
    got = io.plane_stack([torch.empty(0, 3), torch.empty(0, 3)])
    assert got.shape == (2, 0, 3)


@cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_pinned_stack_is_pinned_and_bitwise(dtype):
    items = _samples(dtype)
    got = io.plane_stack(items, pin=True)
    assert got.is_pinned() and torch.equal(got, torch.stack(items))


@cuda
def test_a_pinned_collate_pins_every_tensor_and_leaves_numpy_alone():
    import numpy as np

    subjects = [
        {"x": t, "n": i, "meta": {"v": t[0]}, "np": np.full(3, i), "name": f"s{i}"}
        for i, t in enumerate(_samples(torch.float32))
    ]
    plain, pinned = io.plane_collate(subjects), io.plane_collate(subjects, pin=True)
    for k in ("x", "n"):
        assert pinned[k].is_pinned() and torch.equal(pinned[k], plain[k])
    assert pinned["meta"]["v"].is_pinned()
    assert isinstance(pinned["np"], np.ndarray) and pinned["name"] == plain["name"]


def _aliased():
    base = torch.randn(4, 3, 8, 6, dtype=torch.complex64)
    real = torch.view_as_real(base)
    return {
        "kspace": {"data": base, "affine": torch.eye(4)},
        "input": {"data": base},
        "target": [base[:, :1], real[..., 0]],
        "other": torch.arange(5.0),
        "conj": torch.randn(3, dtype=torch.complex64).conj(),
        "empty": torch.empty(0),
        "label": "x",
    }


def _groups(batch) -> list[list[int]]:
    """Leaf indices partitioned by data pointer: which views alias which."""
    leaves: list = []
    transfer._leaves(batch, leaves)
    g: dict[int, list[int]] = {}
    for i, x in enumerate(leaves):
        if x.numel():
            g.setdefault(x.data_ptr(), []).append(i)
    return sorted(g.values())


def _assert_same_structure(got, ref) -> None:
    assert _groups(got) == _groups(ref)
    a, b = [], []
    transfer._leaves(got, a), transfer._leaves(ref, b)
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape and x.stride() == y.stride() and x.dtype == y.dtype
        assert torch.equal(x.cpu().resolve_conj(), y.resolve_conj())
    assert got["label"] == "x"


def test_remap_keeps_one_storage_per_group_and_every_view():
    batch = _aliased()
    got = transfer._remap(
        batch, lambda x: True, lambda ss: [s.clone() for s in ss], lambda x: x.clone()
    )
    _assert_same_structure(got, batch)
    k = got["kspace"]["data"]
    assert got["input"]["data"].untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
    assert got["target"][1].untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
    assert k.untyped_storage().data_ptr() != batch["kspace"]["data"].untyped_storage().data_ptr()


def test_an_offset_view_copies_only_its_span():
    base = torch.arange(1000.0)
    seen = []

    def copy(ss):
        seen.extend(s.numel() for s in ss)
        return [s.clone() for s in ss]

    got = transfer._remap({"v": base[700:710]}, lambda x: True, copy, lambda x: x)
    assert torch.equal(got["v"], base[700:710]) and seen[0] <= 10 * 4 + transfer._ALIGN


@cuda
def test_pin_batch_packs_every_storage_into_one_slab():
    batch = _aliased()
    got = transfer.pin_batch(batch)
    _assert_same_structure(got, batch)
    assert all(x.is_pinned() for x in transfer.device_storages(got))
    assert _storages(got) == 2  # the slab, and the conj view moved on its own
    assert got["kspace"]["data"].data_ptr() % transfer._ALIGN == 0
    assert transfer.pin_batch(got)["kspace"]["data"] is got["kspace"]["data"]


@cuda
@pytest.mark.parametrize("pinned", [False, True])
def test_to_device_keeps_aliases_and_bytes(pinned):
    batch = _aliased()
    if pinned:
        batch = transfer.pin_batch(batch)
    got = transfer.to_device(batch, "cuda")
    _assert_same_structure(got, batch)
    assert got["kspace"]["data"].is_cuda
    assert transfer.to_device(got, "cuda")["other"] is got["other"]


@cuda
def test_to_device_on_a_side_stream():
    batch, side = transfer.pin_batch(_aliased()), torch.cuda.Stream()
    got = transfer.to_device(batch, "cuda", stream=side)
    torch.cuda.current_stream().wait_stream(side)
    _assert_same_structure(got, batch)


@cuda
@pytest.mark.parametrize("depth", [1, 3])
def test_the_prefetcher_yields_every_batch_in_order_bitwise(depth):
    host = [
        transfer.pin_batch({"x": torch.full((64, 64), float(i)), "i": torch.tensor(i)})
        for i in range(5)
    ]
    got = list(transfer.DevicePrefetcher(host, "cuda", depth=depth))
    assert len(got) == 5
    for i, b in enumerate(got):
        assert b["x"].is_cuda and torch.equal(b["x"].cpu(), host[i]["x"]) and b["i"].item() == i


def test_the_prefetcher_refuses_a_non_cuda_device():
    with pytest.raises(ValueError, match="not CUDA"):
        transfer.DevicePrefetcher([], "cpu")


@pytest.mark.parametrize("depth", [0, -1, 1.5, True, "2"])
def test_the_prefetcher_refuses_a_depth_that_is_not_a_positive_int(depth):
    with pytest.raises(ValueError, match="int >= 1"):
        transfer.DevicePrefetcher([], "cuda", depth=depth)


def test_the_prefetch_depth_defaults_to_two_and_reads_back():
    assert transfer.DevicePrefetcher([], "cuda").depth == 2


@cuda
def test_the_item_pass_pins_in_the_native_collate():
    plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
    from spectramr.data.plane._native import native

    g = torch.Generator().manual_seed(3)
    subjects = [
        plane.Subject(
            a=plane.ScalarImage(tensor=torch.randn(1, 4, 5, 2, generator=g)),
            b=plane.ScalarImage(tensor=torch.randn(1, 3, 5, 2, generator=g)),
        )
        for _ in range(6)
    ]
    ds = plane.SubjectsDataset(subjects)
    out = {}
    for pin in (False, True):
        # One thread: batch 2 starts after batch 1 has sized the slab (with N workers, the
        # first N batches start before any size is known and are pinned per buffer).
        live = native.plane_item_pass(ds, True, [[0, 1, 2], [3, 4, 5]], 0, 5, None, 0, 1, pin=pin)
        out[pin] = list(live)
    for a, b in zip(out[False], out[True], strict=True):
        for k in ("a", "b"):
            assert b[k]["data"].is_pinned() and not a[k]["data"].is_pinned()
            assert torch.equal(a[k]["data"], b[k]["data"])
    # The first batch sizes the slab; from the second on, the batch is one pinned storage.
    assert _storages(out[True][0]) >= 2 and _storages(out[True][1]) == 1
    assert _storages(transfer.to_device(out[True][1], "cuda")) == 1
