"""A drawn vein takes the late course of the region it drains."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.functional_drains import drained
from spectramr_io.functional_networks import Veins
from spectramr_io.functional_paradigm import blocks
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_ops import tissue_mask
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_volume import paint_vessels


def head(device="cpu"):
    maps = render_volume(pt.PatientSpec("brain", "healthy", 3), matrix=64, fov_mm=224.0, slices=3,
                         slice_mm=5.0, field_t=3.0, device=device)  # fmt: skip
    return paint_vessels(maps, {"vein": Path([[20.0, 20.0, -20.0], [20.0, 20.0, 20.0]], 4.0)})


def regions(maps):
    """Two discs, 12 mm and 60 mm from the axis of the vein."""
    n = maps[0].pd.shape[-1]
    place = (torch.arange(n, device=maps[0].pd.device) + 0.5 - n / 2) * 224.0 / n
    y, x = torch.meshgrid(place, place, indexing="ij")
    discs = [(x - 32.0) ** 2 + (y - 20.0) ** 2 < 25, (x + 40.0) ** 2 + (y - 20.0) ** 2 < 25]
    return torch.stack([torch.stack([d] * len(maps)) for d in discs])


def test_the_nearest_region_owns_the_vein():
    maps = head()
    masks = regions(maps)
    got = drained(maps, masks, ("vein",), 15.0)
    blood = torch.stack([tissue_mask(m, "blood") for m in maps])
    assert int(got[0].sum()) > 20 and not bool(got[1].any())
    assert not bool((got[0] & ~blood).any()) and not bool((got.any(0) & masks.any(0)).any())
    # A wide reach takes the whole vein, and no cell twice.
    wide = drained(maps, masks, ("vein",), 200.0)
    assert int(wide.sum(0).max()) == 1 and bool((wide.any(0) >= got.any(0)).all())


@pytest.mark.parametrize("family", ["echo_planar", "spin_echo_planar"])
def test_the_vein_has_the_late_course_of_its_region(family):
    maps = head()
    veins = Veins(ratio=4.0, delay_s=0.0, vessels=("vein",), spin_echo=1.5)
    spec = FunctionalSpec(blocks(on_s=8, off_s=4, count=1), 2, masks=regions(maps), veins=veins)
    more: dict[str, Any] = {"te_ms": 80.0} if family.startswith("spin") else {}
    out = functional_series(
        maps, ScannerCondition(3.0, 1, coil_seed=None),
        FunctionalProtocol(4, matrix=(64, 64), family=family, tr_s=3.0, **more), spec, noise_seed=None,
    )  # fmt: skip
    ratio = 1.5 if more else 4.0
    assert torch.allclose(out.vein_courses, ratio * out.courses, rtol=1e-5)
    assert out.record["veins"]["vessels"] == ["vein"] and out.record["veins"]["cells"][0] > 0
    assert float(out.vein_fraction.max()) > 0


def test_refusals():
    maps = head()
    masks = regions(maps)
    with pytest.raises(ValueError, match="no painted vessel"):
        drained(maps, masks, ("sinus",), 15.0)
    with pytest.raises(ValueError, match="lies within"):
        drained(maps, masks[1:], ("vein",), 5.0)
    wrong: Any = "vein"
    with pytest.raises(ValueError, match="tuple of names"):
        Veins(vessels=wrong)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_drains_as_the_cpu():
    a, b = (drained(m, regions(m), ("vein",), 15.0).cpu() for m in (head(), head("cuda")))
    assert float((a != b).double().mean()) < 1e-4
