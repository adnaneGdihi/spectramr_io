"""The samples of a play by tissue summed over its cells: against the engine that follows every cell, and
the choice between the sum and the fit."""

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io import scanner_tissue_direct as direct
from spectramr_io import scanner_tissue_sum as tissue_sum
from spectramr_io.functional_nuisance import HeadMotion, Nuisance
from spectramr_io.functional_paradigm import Events
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device"))]  # fmt: skip
SPEC = FunctionalSpec(Events((0.0,), (1000.0,)), 1, radius_mm=15)
MOVES = Nuisance(motion=HeadMotion(walk_mm=1.0, walk_deg=1.0, jerk_rate=0.0), seed=3)
ALL, NONE = ({"cuda": n, "cpu": n} for n in (10**9, 0))


def run(device, hz, *, volumes=4, method="shared", spread=None):
    """A head in a field that rises by ``hz`` from its left to its right."""
    size = {"matrix": 32, "fov_mm": 224.0, "slices": 1, "slice_mm": 5.0, "field_t": 3.0}
    maps = render_volume(pt.PatientSpec("brain", "healthy", 3), **size, device=device)
    shape = maps[0].pd.shape[-2:]
    ramp = torch.linspace(-0.5, 0.5, shape[1], device=device).expand(shape)
    if spread is not None:
        spread = torch.tensor(spread, device=device)[:, None, None].expand(3, *shape).contiguous()
    scanner = ScannerCondition(
        3.0, n_coils=2, coil_seed=1, b0_hz=hz * ramp, b0_spread_hz=spread,
        errors=ScannerErrors(gradient_delay_us=(1.0, 0.0, 0.0)),
    )  # fmt: skip
    protocol = FunctionalProtocol(volumes, matrix=(32, 32), tr_s=2.0, te_ms=35.0)
    return functional_series(
        maps, scanner, protocol, SPEC, nuisance=MOVES, noise_seed=None, method=method
    )


def spied(monkeypatch):
    """What the plays do: ``"sum"``, or the number of poses a fit sees."""
    did, fitted, summed = [], tissue_sum.expansion, tissue_sum.summed

    def fit(seen, rows, *rest):
        did.append(len(torch.unique(rows.pose)))
        return fitted(seen, rows, *rest)

    monkeypatch.setattr(tissue_sum, "expansion", fit)
    monkeypatch.setattr(tissue_sum, "summed", lambda *a: did.append("sum") or summed(*a))
    return did


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spread", [None, (0.0, 4.0, 12.0)])
def test_the_sum_agrees_with_the_cells(device, spread, monkeypatch):
    monkeypatch.setattr(direct, "_CELLS_OF_IMAGE", ALL)
    did = spied(monkeypatch)
    mine = run(device, 300.0, spread=spread)
    assert set(did) == {"sum"}
    full = run(device, 300.0, spread=spread, method="cells")
    assert len(np.unique(full.motion, axis=0)) == 4
    assert (mine.kspace - full.kspace).abs().amax() < 1e-5 * full.kspace.abs().amax()


@pytest.mark.parametrize("device", DEVICES)
def test_the_sum_in_parts_is_the_same(device, monkeypatch):
    monkeypatch.setattr(direct, "_CELLS_OF_IMAGE", ALL)
    whole = run(device, 300.0).kspace
    monkeypatch.setattr(direct, "_CHUNK", 1 << 16)
    parts = run(device, 300.0).kspace
    assert (whole - parts).abs().amax() < 1e-6 * whole.abs().amax()


@pytest.mark.parametrize("device", DEVICES)
def test_the_precision_of_a_training_does_not_reach_the_sum(device, monkeypatch):
    monkeypatch.setattr(direct, "_CELLS_OF_IMAGE", ALL)
    want, product, allowed = run(device, 300.0).kspace, torch.Tensor.__matmul__, []
    flags = torch.backends.cuda.matmul

    def spy(a, b):
        if a.dtype == torch.float32 and a.shape[1] > 1000:
            allowed.append(flags.allow_tf32)
        return product(a, b)

    before, flags.allow_tf32 = flags.allow_tf32, True
    monkeypatch.setattr(torch.Tensor, "__matmul__", spy)
    try:
        with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
            got = run(device, 300.0).kspace
        assert flags.allow_tf32
    finally:
        flags.allow_tf32 = before
    assert allowed and not any(allowed)
    assert (got - want).abs().amax() < 1e-6 * want.abs().amax()


@pytest.mark.parametrize(
    ("hz", "cells", "want"), [(0.0, 150, {4}), (300.0, 150, {"sum"}), (300.0, 0, {1})]
)
def test_what_is_faster_is_chosen(hz, cells, want, monkeypatch):
    """Without a field the poses are fitted together, with one the cells are summed, and a slice of more
    cells than that is worth is fitted pose by pose."""
    monkeypatch.setattr(direct, "_CELLS_OF_IMAGE", {"cuda": cells, "cpu": cells})
    did = spied(monkeypatch)
    run("cpu", hz)
    assert set(did) == want


def test_the_fit_of_each_pose_agrees_with_the_cells(monkeypatch):
    monkeypatch.setattr(direct, "_CELLS_OF_IMAGE", NONE)
    fitted, full = run("cpu", 300.0), run("cpu", 300.0, method="cells")
    assert (fitted.kspace - full.kspace).abs().amax() < 2e-4 * full.kspace.abs().amax()


def test_the_images_of_a_fit_follow_the_field():
    """Two for every turn between the cells: 100 Hz over 40 ms are four turns."""
    b0 = torch.tensor([[0.0, 100.0], [900.0, 50.0]])
    seen = dataclasses.make_dataclass("Field", ["b0"])(b0)
    cells = dataclasses.make_dataclass("Few", ["index", "pd", "ppm_hz"])(
        torch.tensor([0, 1, 3]), b0[0], torch.tensor([0.0, 440.0, 0.0])
    )
    times = np.array([[0.01, 0.02], [0.04, 0.05]])
    assert direct.images_of(seen, cells, times) == pytest.approx(13.0)
    assert direct.worth(cells, 13.0) and not direct.worth(cells, 0.001)


def test_a_field_carried_by_the_cells_counts_for_the_fit():
    seen = dataclasses.make_dataclass("Field", ["b0"])(torch.zeros((1, 100)))
    own = torch.linspace(-50.0, 50.0, 100)
    cells = dataclasses.make_dataclass("Few", ["index", "pd", "ppm_hz"])(
        torch.arange(100), own, own
    )
    times = np.array([[0.01, 0.02], [0.04, 0.05]])
    assert direct.images_of(seen, cells, times) == pytest.approx(13.0)
