"""The status text on the host: the op namespaces, and a call whose context was dropped."""

from __future__ import annotations

import pytest
from spectramr_io import _native, gpu_status

pytestmark = pytest.mark.skipif(
    not hasattr(_native, "gpu_stage_message"), reason="built without the cuda feature"
)


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setattr(gpu_status, "_OPS", ["ZNormalization"])
    monkeypatch.setattr(gpu_status, "_CALLS", gpu_status.OrderedDict())
    return gpu_status


def test_the_namespace_of_an_op_is_decided_in_one_place():
    kinds = {
        n: gpu_status._kind(n) for n in ("ZNormalization", "masks:vd2d", "twin/noise", "masks:a/b")
    }
    assert kinds == {
        "ZNormalization": "stage",
        "masks:vd2d": "masks",
        "twin/noise": "degrade",
        "masks:a/b": "masks",
    }


def test_a_kept_call_names_its_item_and_a_dropped_one_says_so(table):
    half = [1, 1, 1, 1, 7, 0, 0, 0, 0, 0]
    table._CALLS[7] = (("a.h5", "b.h5"), ({}, {}), "target")
    kept = table._text(half, (0.0, 0.0))
    assert kept.startswith("b.h5: ") and "dropped" not in kept
    del table._CALLS[7]
    lost = table._text(half, (0.0, 0.0))
    assert lost.startswith("item 1: ") and f"older than the last {table._KEPT} device calls" in lost
