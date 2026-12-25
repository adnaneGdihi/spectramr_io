"""The CUDA sampler against the CPU sampler on every patient kind."""

from __future__ import annotations

import pytest
import torch
from _patient import render
from spectramr_io import gpu
from spectramr_io import patient_twin as pt

pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA build and a GPU"
)


@pytest.mark.parametrize("anatomy,pathology,stage", pt.list_patients())
def test_cuda_matches_cpu(anatomy, pathology, stage):
    spec = pt.PatientSpec(anatomy, pathology, 11, stage=stage)
    host, device = render(spec), render(spec, device="cuda")
    assert device.labels.device.type == "cuda"
    # Folded boundaries use the device's libm: a cell on an edge may take the other tissue.
    moved = (host.labels != device.labels.cpu()).float().mean()
    assert moved <= 1e-4, f"{float(moved):.2e} of the cells differ"
    same = host.labels == device.labels.cpu()
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm", "lesion"):
        got = getattr(device, name).cpu()
        assert torch.equal(getattr(host, name)[same], got[same]), name
