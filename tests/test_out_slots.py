"""``plane_item_pass(..., out_slots=True)``: a ``collate_fn`` with ``layout(samples)`` writes the
batch straight into the batch's slab (one host write); off, the pass is today's. A collate that
ignores ``out`` raises instead of being copied, ``PlanePass.slab_bytes`` is the sum of the
aligned views and ``PlanePass.applied_mode`` names what the pass did. ``out_slots`` is meant for
``pin=True``: pageable, every batch allocates a fresh slab. The pageable slab (``pin=False``) runs everywhere; the pinned one needs CUDA."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch

io = pytest.importorskip("spectramr_io")
pytest.importorskip("spectramr_io.subjects.draws", exc_type=ImportError)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs CUDA")

ALIGN = 256
BATCHES = [[0, 1, 2], [3, 4, 5], [6]]  # a short last batch: slab_bytes is the max over batches


class _Items(torch.utils.data.Dataset):
    """Odd-sized keys of four itemsizes, so the slab carries alignment padding."""

    def __len__(self) -> int:
        return 7

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(2, 3, 5, generator=g)
        return {
            "x": x,
            "k": torch.complex(x[0], -x[1]),
            "m": x[1, 0] > 0,
            "n": torch.tensor(i),
            "name": f"s{i}",
        }


def _tensors(sample):
    return {k: v for k, v in sample.items() if isinstance(v, torch.Tensor)}


class _Stack:
    """A collate_fn with the plane strategies' contract: ``out`` names keys written in place."""

    def layout(self, samples):
        return {k: ((len(samples), *v.shape), v.dtype) for k, v in _tensors(samples[0]).items()}

    def __call__(self, samples, out=None):
        out = out or {}
        batch = {
            k: torch.stack([s[k] for s in samples], out=out.get(k)) for k in _tensors(samples[0])
        }
        batch["name"] = [s["name"] for s in samples]
        return batch


def _pass(collate, **kw):
    return io.plane_item_pass(_Items(), False, BATCHES, 0, 1, None, 0, 1, collate=collate, **kw)


def _reference():
    ds, f = _Items(), _Stack()
    return [f([ds[i] for i in b]) for b in BATCHES]


def _storage(t):
    return t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()


def _aligned_sum(batch):
    return sum(-(-t.numel() * t.element_size() // ALIGN) * ALIGN for t in _tensors(batch).values())


def _assert_bitwise(got, want):
    assert got.keys() == want.keys() and got["name"] == want["name"]
    for k, w in _tensors(want).items():
        g = got[k]
        assert (g.dtype, g.shape, g.stride()) == (w.dtype, w.shape, w.stride()), k
        assert torch.equal(g.view(torch.uint8), w.view(torch.uint8)), k


@pytest.mark.parametrize("kw", [{}, {"out_slots": False}], ids=["default", "off"])
def test_out_slots_off_is_todays_pass_byte_for_byte(kw):
    got = list(_pass(_Stack(), **kw))
    for g, w in zip(got, _reference(), strict=True):
        _assert_bitwise(g, w)
        # Today's Python collate path: every key its own storage, no slab.
        assert len({_storage(t)[0] for t in _tensors(g).values()}) == len(_tensors(g))


def test_out_slots_off_records_no_slab():
    live = _pass(_Stack())
    list(live)
    assert live.slab_bytes == 0


def test_out_slots_writes_every_key_into_one_slab_at_aligned_offsets():
    got = list(_pass(_Stack(), out_slots=True))
    for g, w in zip(got, _reference(), strict=True):
        _assert_bitwise(g, w)
        slabs = {_storage(t) for t in _tensors(g).values()}
        assert len(slabs) == 1
        ((base, nbytes),) = slabs
        spans = []
        for k, t in _tensors(g).items():
            off, n = t.data_ptr() - base, t.numel() * t.element_size()
            assert off % ALIGN == 0 and off >= 0 and off + n <= nbytes, k
            assert t.is_contiguous() and not t.is_pinned(), k
            spans.append((off, off + n))
        spans.sort()
        assert all(a[1] <= b[0] for a, b in pairwise(spans))
        assert nbytes == _aligned_sum(g)  # sized exactly from the layout


def test_slab_bytes_is_the_largest_sum_of_aligned_views():
    live = _pass(_Stack(), out_slots=True)
    got = list(live)
    sums = [_aligned_sum(g) for g in got]
    assert sums[-1] < sums[0] and live.slab_bytes == max(sums) > 0


def test_a_live_batch_keeps_its_slab_while_later_batches_are_collated():
    # Two workers, window 2: batches are collated while earlier ones are held by the consumer.
    live = io.plane_item_pass(
        _Items(), False, BATCHES, 0, 1, None, 2, 2, collate=_Stack(), out_slots=True
    )
    held = list(live)
    ranges = sorted(_storage(next(iter(_tensors(g).values()))) for g in held)
    assert all(a[0] + a[1] <= b[0] for a, b in pairwise(ranges))
    for g, w in zip(held, _reference(), strict=True):
        _assert_bitwise(g, w)


class _Ignores(_Stack):
    def __call__(self, samples, out=None):
        return super().__call__(samples)


class _Copies(_Stack):
    def __call__(self, samples, out=None):
        b = super().__call__(samples, out)
        b["x"] = b["x"].clone()
        return b


class _Retypes(_Stack):
    def __call__(self, samples, out=None):
        b = super().__call__(samples, out)
        b["m"] = b["m"].view(torch.uint8)  # same address, shape and strides, other dtype
        return b


class _Transposes(_Stack):
    def __call__(self, samples, out=None):
        b = super().__call__(samples, out)
        b["x"] = b["x"].transpose(1, 2)  # same address, other strides
        return b


class _Drops(_Stack):
    def __call__(self, samples, out=None):
        b = super().__call__(samples, out)
        del b["k"]
        return b


@pytest.mark.parametrize(
    "collate", [_Ignores(), _Copies(), _Transposes(), _Retypes(), _Drops()], ids=lambda c: type(c).__name__
)
def test_a_collate_that_does_not_return_its_out_slots_raises(collate):
    with pytest.raises(RuntimeError, match="is not the out slot it was given") as e:
        list(_pass(collate, out_slots=True))
    assert any("stage 'collate'" in n for n in getattr(e.value, "__notes__", []))


def test_a_collate_without_out_raises_instead_of_copying():
    class _NoOut(_Stack):
        def __call__(self, samples):
            return super().__call__(samples)

    with pytest.raises(TypeError, match="out"):
        list(_pass(_NoOut(), out_slots=True))


def test_out_slots_needs_a_collate_with_layout_at_pass_creation():
    with pytest.raises(TypeError, match="layout"):
        _pass(lambda samples, out=None: samples, out_slots=True)
    with pytest.raises(ValueError, match="native collate"):
        io.plane_item_pass(_Items(), False, BATCHES, 0, 1, None, 0, 1, out_slots=True)


@pytest.mark.parametrize(
    "layout",
    [
        lambda s: [("x", ((3,), torch.float32))],
        lambda s: {"x": ((3, 2, 3, 5), "float32")},
        lambda s: {"x": ((3, -2), torch.float32)},
        lambda s: {"x": (3, torch.float32)},
    ],
    ids=["not-a-dict", "dtype-not-torch", "negative-dim", "shape-not-a-sequence"],
)
def test_a_malformed_layout_raises(layout):
    class _Bad(_Stack):
        pass

    _Bad.layout = lambda self, samples: layout(samples)
    with pytest.raises(TypeError, match=r"collate_fn\.layout"):
        list(_pass(_Bad(), out_slots=True))


def test_a_key_outside_the_layout_passes_through_and_a_slot_alias_stays_an_alias():
    class _Extra(_Stack):
        def __call__(self, samples, out=None):
            b = super().__call__(samples, out)
            b["x0"] = b["x"][:, 0]  # views a slot
            b["idx"] = torch.arange(len(samples))  # not in the layout
            return b

    for b in _pass(_Extra(), out_slots=True):
        assert _storage(b["x0"]) == _storage(b["x"]) and torch.equal(b["x0"], b["x"][:, 0])
        assert torch.equal(b["idx"], torch.arange(len(b["name"])))


@cuda
def test_pinned_out_slots_are_one_pinned_storage_and_bitwise():
    live = _pass(_Stack(), pin=True, out_slots=True)
    got = list(live)
    for g, w in zip(got, _reference(), strict=True):
        _assert_bitwise(g, w)
        assert len({_storage(t) for t in _tensors(g).values()}) == 1
        assert all(t.is_pinned() for t in _tensors(g).values())
    assert live.slab_bytes == max(_aligned_sum(g) for g in got)


@cuda
def test_pinned_out_slots_refuse_a_collate_that_ignores_out():
    with pytest.raises(RuntimeError, match="is not the out slot"):
        list(_pass(_Ignores(), pin=True, out_slots=True))


class _Grows(_Stack):
    """Writes ``key`` wider than its layout says: torch resizes the live view in place."""

    def __init__(self, key, extra):
        self.key, self.extra, self.neighbour = key, extra, None

    def __call__(self, samples, out=None):
        b = super().__call__(samples, out)
        wide = [s[self.key].reshape(-1)[:1].expand(self.extra) for s in samples]
        rows = [torch.cat([s[self.key].reshape(-1), w]) for s, w in zip(samples, wide, strict=True)]
        b[self.key] = torch.stack(rows, out=out[self.key])
        self.neighbour = out["k"].clone()
        return b


def test_a_collate_that_resizes_its_slot_raises_and_the_neighbour_is_intact():
    f = _Grows("x", 1)  # 5 -> 6 floats a row: the overflow stays in the slot's padding
    with pytest.raises(RuntimeError, match="is not the out slot it was given"):
        list(_pass(f, out_slots=True))
    want = torch.stack([_Items()[i]["k"] for i in BATCHES[0]])
    assert torch.equal(f.neighbour, want)


def test_a_collate_that_grows_its_slot_past_the_slab_end_raises():
    with pytest.raises(RuntimeError, match=r"out slot|resize"):
        list(_pass(_Grows("n", 200), out_slots=True))


def test_a_batch_that_raises_on_get_is_not_read_as_a_dropped_key():
    class _Boom(dict):
        def __getitem__(self, key):
            if key == "k":
                raise ValueError("boom")
            return super().__getitem__(key)

    class _Raises(_Stack):
        def __call__(self, samples, out=None):
            return _Boom(super().__call__(samples, out))

    with pytest.raises(ValueError, match="boom"):
        list(_pass(_Raises(), out_slots=True))


def test_a_native_collate_without_pinning_records_no_slab():
    live = _pass(None, pin=False)
    list(live)
    assert live.slab_bytes == 0 and live.applied_mode == "pageable"


def test_a_pass_reports_what_it_applied():
    for kw, mode in [({}, "pageable"), ({"out_slots": True}, "out_slots")]:
        live = _pass(_Stack(), **kw)
        assert live.applied_mode == "pageable"  # nothing ran yet
        list(live)
        assert live.applied_mode == mode


@cuda
def test_a_pinned_pass_reports_pin_batch_or_native_slab():
    live = _pass(_Stack(), pin=True)
    list(live)
    assert live.applied_mode == "pin_batch" and live.slab_bytes == 0
    live = _pass(None, pin=True)
    list(live)  # the first batch is served per buffer, the next ones from a slab
    assert live.applied_mode == "native_slab" and live.slab_bytes > 0


def test_consecutive_batches_never_share_a_slab_while_the_first_is_alive():
    batches = [[i % 7, (i + 1) % 7] for i in range(8)]
    live = io.plane_item_pass(
        _Items(), False, batches, 0, 1, None, 2, 2, collate=_Stack(), out_slots=True
    )
    it = iter(live)
    first = next(it)
    rest = list(it)  # later batches are collated while `first` is held
    held = [first, *rest]
    ranges = sorted(_storage(next(iter(_tensors(g).values()))) for g in held)
    assert len(ranges) == len(batches) and len({r[0] for r in ranges}) == len(ranges)
    assert all(a[0] + a[1] <= b[0] for a, b in pairwise(ranges))
    ds, f = _Items(), _Stack()
    for g, b in zip(held, batches, strict=True):
        _assert_bitwise(g, f([ds[i] for i in b]))
