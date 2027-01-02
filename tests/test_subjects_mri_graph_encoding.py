"""``GraphEncodingTransform``: its entries, its options and its per-sample subsample."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import kspace, scoped


def test_without_a_subsample_every_sample_is_a_node():
    out = scoped(sio.GraphEncodingTransform(4, 64), kspace())
    assert out["graph_nodes"].shape == (2, 64, 5)
    assert (out["graph_h"], out["graph_w"], out["graph_k_neighbors"]) == (8, 8, 4)


def test_the_subsample_is_fixed_by_the_seed_and_the_sample():
    def nodes(seed, file_id="f"):
        s = kspace()
        s["file_id"] = file_id
        return scoped(sio.GraphEncodingTransform(4, 20, run_seed=seed), s)["graph_nodes"]

    assert nodes(1).shape == (2, 20, 5) and torch.equal(nodes(1), nodes(1))
    assert not torch.equal(nodes(1), nodes(2)) and not torch.equal(nodes(1), nodes(1, "g"))


@pytest.mark.parametrize("name", ["k_neighbors", "max_nodes"])
@pytest.mark.parametrize("value", [0, True, 2.0])
def test_a_count_that_is_no_positive_int_is_refused(name, value):
    with pytest.raises(ValueError, match=f"{name} must be an int >= 1"):
        sio.GraphEncodingTransform(**{name: value})
