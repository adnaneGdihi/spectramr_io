"""The one dispatch point: the batch's device picks the backend, and nothing reaches the host
behind the caller's back."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import dispatch  # noqa: E402


def test_a_cpu_batch_runs_the_host_path_and_stamps_it():
    prov: dict = {}
    batch = {"input": torch.zeros(1, 1, 4, 4, 1)}
    out = dispatch.apply("Ghosting", batch, {}, host=lambda b: {**b, "ran": True}, provenance=prov)
    assert out["ran"] and prov == {"backends": {"Ghosting": "cpu"}}


def test_a_cpu_batch_without_a_host_path_raises():
    with pytest.raises(ValueError, match="pass host="):
        dispatch.apply("Ghosting", {"input": torch.zeros(1)}, {})


def test_mixed_devices_and_tensorless_batches_raise():
    meta = torch.zeros(1, device="meta")
    with pytest.raises(ValueError, match="mixes devices"):
        dispatch.device_type({"a": torch.zeros(1), "b": meta})
    with pytest.raises(ValueError, match="no tensor"):
        dispatch.device_type({"file_id": ["a"]})


def test_a_device_without_a_backend_raises_naming_the_stage():
    with pytest.raises(NotImplementedError, match="Ghosting: no meta backend"):
        dispatch.apply("Ghosting", {"input": torch.zeros(1, device="meta")}, {})
