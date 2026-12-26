"""The device of a parametrised ``spectramr_io.spatial`` test."""

from __future__ import annotations

import pytest
import torch


def device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device(name)
