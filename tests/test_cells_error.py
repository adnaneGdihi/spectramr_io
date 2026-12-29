"""The stated error of a number of cells is the spread over scans, with a tube brighter or weaker than the cells."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import fluorine as fl
from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io.nuclei import FLUORINE
from spectramr_io.scanner_twin import ScannerCondition

N, FOV, NOISE = 32, 256.0, 0.08


def scan_with(tube_mm: float):
    spec = pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0)
    maps = replace(pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0), slice_mm=10.0)
    limits: dict[str, Any] = dict(FLUORINE.limits())
    seq = sl.parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=10.0, tr_ms=100.0, te_ms=5.0,
                             flip_deg=40.0, dwell_us=40.0, dummies=20, **limits)  # fmt: skip
    depots = [fl.CellDepot((30.0, 0.0), 20.0, 2e7)]
    tube = fl.ReferenceTube((104.0, 96.0), 12.0, tube_mm)
    return fl.acquire_fluorine(
        seq, maps, ScannerCondition(3.0, 1, coil_seed=1), depots, tube, matrix=(N, N), noise_seed=None
    )  # fmt: skip


@pytest.mark.parametrize("tube_mm", [300.0, 100.0])
def test_the_error_is_the_spread_over_noise(tube_mm):
    clean = scan_with(tube_mm)
    at = (torch.arange(N) - N // 2) * FOV / N
    y, x = torch.meshgrid(at, at, indexing="ij")
    region, tube = torch.hypot(x - 30, y) < 28, torch.hypot(x - 104, y - 96) < 10
    known = {"tube_mm": tube_mm, "spins_per_cell": 5e12}
    draw = torch.Generator().manual_seed(5)
    size = NOISE * float(scan_with(100.0).kspace.abs().max())
    seen, said = [], []
    for _ in range(400):
        noise = size * torch.randn(clean.kspace.shape, dtype=torch.complex64, generator=draw)
        got = fl.count_cells(replace(clean, kspace=clean.kspace + noise), region, tube, **known)
        seen.append(got["cells"])
        said.append(got["error"])
    assert float(torch.tensor(said).median()) == pytest.approx(
        float(torch.tensor(seen).std()), rel=0.15
    )
