"""GraphEncodingTransform's subsample order drawn on the device, one chain per (item, slice),
against the host's own permutation, bitwise."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from test_stage_cuda_heads import GPU, _both  # noqa: E402


@GPU
@pytest.mark.parametrize("max_nodes", [300, 3071, 9000])
def test_graph_encoding_device_permutation_is_the_host_one(max_nodes) -> None:
    """A short prefix, a prefix of all but one node, and one past the shared-memory copy (8192)."""
    hw = (64, 48) if max_nodes < 9000 else (100, 96)
    import _heads_cases as H

    x = H._x((2, *hw, 3), torch.complex64)
    opts = {"k_neighbors": 4, "max_nodes": max_nodes, "normalize_coords": True, "run_seed": 5}
    stamps = [{"slice_index": 1}, {"slice_index": 4}]
    _, want, dev = _both("GraphEncodingTransform", opts, {"kspace": x}, stamps)
    for key in ("graph_nodes", "graph_h", "graph_w", "graph_k_neighbors"):
        assert H.same_bits(torch.as_tensor(dev[key]), torch.as_tensor(want[key])), key
