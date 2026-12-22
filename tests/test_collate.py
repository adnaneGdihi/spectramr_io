"""The collate bindings: thread-count independence, caller-owned outputs, refusals."""

from __future__ import annotations

import pytest
import spectramr_io as native
import torch


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = [(4, 250, 300, 1), (4, 256, 290, 1), (4, 256, 300, 1)]
    return [
        {"kspace": torch.complex(torch.randn(s, generator=g), torch.randn(s, generator=g)), "id": k}
        for k, s in enumerate(shapes)
    ]


@pytest.mark.parametrize("strategy", ["image", "slab"])
def test_threads_do_not_change_a_byte(strategy):
    batch = _batch()
    runs = [native.collate_image(strategy, batch, {}, None, t) for t in (1, 3, 4, 7)]
    for r in runs[1:]:
        assert torch.equal(_bits(r["kspace"]), _bits(runs[0]["kspace"]))
        assert r["kspace_padding"] == runs[0]["kspace_padding"]


def test_into_writes_the_callers_tensor_and_checks_it():
    batch = _batch(1)
    layout = native.collate_layout("image", batch, {"squeeze_depth_dim": True})
    shape, dtype = layout["kspace"]
    assert shape == (3, 4, 256, 300) and dtype == torch.complex64
    out = torch.full(shape, complex(7, 7), dtype=dtype)
    got = native.collate_image("image", batch, {"squeeze_depth_dim": True}, {"kspace": out}, 2)
    assert got["kspace"] is out
    want = native.collate_image("image", batch, {"squeeze_depth_dim": True})
    assert torch.equal(_bits(out), _bits(want["kspace"]))
    for bad in (torch.empty(shape), torch.empty(3, 4, 256, 299, dtype=dtype), out.transpose(2, 3)):
        with pytest.raises((ValueError, TypeError)):
            native.collate_image("image", batch, {"squeeze_depth_dim": True}, {"kspace": bad})


def test_unknown_options_and_names_raise():
    with pytest.raises(ValueError, match="unknown parameter"):
        native.collate_check_options("image", {"padding": "zeros"})
    with pytest.raises(ValueError, match="unknown parameter"):
        native.collate_check_options("slab", {"squeeze_depth_dim": True})
    with pytest.raises(ValueError, match="Unknown data type: universal"):
        native.collate_strategy("universal")
    with pytest.raises(ValueError, match="Empty batch"):
        native.collate_image("image", [])


def test_mixed_dtypes_are_refused_not_promoted():
    batch = [{"x": torch.zeros(2)}, {"x": torch.zeros(2, dtype=torch.float64)}]
    with pytest.raises(RuntimeError, match="same dtype"):
        native.collate_image("image", batch)


def test_graph_leaves():
    e = [torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0], [0]])]
    got = native.graph_cat(e, 1, [0, 2])
    assert got.tolist() == [[0, 1, 2], [1, 0, 2]]
    assert native.graph_cat([torch.tensor(1.0), torch.tensor(2.0)], None, [0, 0]).tolist() == [
        1.0,
        2.0,
    ]
    assert native.graph_batch_vector([2, 0, 1]).tolist() == [0, 0, 2]
    with pytest.raises(NotImplementedError):
        native.graph_cat([torch.zeros(2, 1), torch.zeros(1, 1)], 0, [0, 2])


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.complex64])
@pytest.mark.parametrize("shape", [(2, 8, 8), (1, 300, 300)])
def test_a_stacked_key_with_a_special_value_raises_its_counts(dtype, shape):
    """The scan that rides on the stack copy sees one inf anywhere, at every thread count."""
    g = torch.Generator().manual_seed(0)
    batch = [{"x": torch.randn(shape, generator=g).to(dtype)} for _ in range(3)]
    want = torch.stack([b["x"] for b in batch])
    for t in (1, 4):
        got = native.collate_image("image", batch, {"validate_nans": True}, None, t)["x"]
        assert torch.equal(_bits(got), _bits(want))
    n = want.numel()
    for item, at in ((0, 0), (1, batch[0]["x"].numel() // 2), (2, -1)):
        dirty = [{"x": b["x"].clone()} for b in batch]
        dirty[item]["x"].view(-1)[at] = float("inf")
        for t in (1, 4):
            with pytest.raises(ValueError, match=rf"Key 'x' carries 1/{n} non-finite .*0 NaN"):
                native.collate_image("image", dirty, {"validate_nans": True}, None, t)
        native.collate_image("image", dirty, {"validate_nans": False})
