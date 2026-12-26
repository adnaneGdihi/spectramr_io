"""The CUDA sampler against the CPU sampler on every patient kind."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
from _patient import render
from spectramr_io import gpu
from spectramr_io import patient_twin as pt

pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA build and a GPU"
)


SEVERAL = [
    pt.PatientSpec(
        "brain", "tumour", 11, tissue_cv=0.1,
        also=(pt.Disease("stroke"), pt.Disease("multiple_sclerosis")),
    ),
    pt.PatientSpec("abdomen", "liver_lesion", 11, also=(pt.Disease("fatty_liver"),)),
]  # fmt: skip
ALL = [pt.PatientSpec(a, p, 11, stage=s) for a, p, s in pt.list_patients()] + SEVERAL


@pytest.mark.parametrize("spec", ALL, ids=lambda s: f"{s.anatomy}-{s.pathology}-{s.stage}")
def test_cuda_matches_cpu(spec):
    host, device = render(spec), render(spec, device="cuda")
    assert device.labels.device.type == "cuda"
    # Folded boundaries use the device's libm: a cell on an edge may take the other tissue.
    moved = (host.labels != device.labels.cpu()).float().mean()
    assert moved <= 1e-4, f"{float(moved):.2e} of the cells differ"
    same = host.labels == device.labels.cpu()
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm", "lesion"):
        got = getattr(device, name).cpu()
        assert torch.equal(getattr(host, name)[same], got[same]), name


@pytest.mark.parametrize(
    "work",
    [
        "from spectramr_io.patient_twin import PatientSpec, render_patient as r\n"
        "r(PatientSpec('brain', 'healthy', 0), matrix=16, fov_mm=240.0, field_t=3.0, device='cuda')",
        "import torch; from spectramr_io.growth_step import Step, advance\n"
        "f = torch.ones(8, 8, device='cuda')\n"
        "advance(f, (f[1:] * 0, f[:, 1:] * 0, None), Step(1, 0.1, 0.1, False, 1.0, 0.0, 0))",
    ],
    ids=["render", "grow"],
)
def test_the_first_cuda_call_of_a_process_starts_the_backend(work):
    done = subprocess.run([sys.executable, "-c", work], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
