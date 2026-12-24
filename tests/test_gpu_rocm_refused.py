"""A ROCm torch calls its device "cuda" as well: the CUDA stage refuses it by name."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")


def test_a_rocm_torch_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(gpu, "_require_build", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.2.4", raising=False)
    with pytest.raises(NotImplementedError, match=r"NVIDIA GPUs only.*ROCm 7\.2\.4"):
        gpu.init.__wrapped__()
