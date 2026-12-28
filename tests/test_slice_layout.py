"""One check and one lookup for the maps that the branches take."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import fluorine as fl
from spectramr_io import hyperpolarised_carbon as hc
from spectramr_io import lung_xenon as lx
from spectramr_io import slice_layout as sl
from spectramr_io import sodium as na
from spectramr_io.nuclei import CARBON, XENON
from spectramr_io.scan_seeds import scan_seed
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_maps import slab
from test_spectroscopy import uniform

SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
NUCLEI = {
    "sodium": lambda maps: na.sodium_pools(maps),
    "fluorine": lambda maps: fl.acquire_fluorine(
        None, maps, SCANNER, [], fl.ReferenceTube((0.0, 0.0), 1.0, 1.0), matrix=(8, 8), noise_seed=None
    ),
    "hyperpolarised_carbon": lambda maps: hc.acquire_carbon(maps, SCANNER, hc.CarbonProtocol(), noise_seed=None),
    "lung_xenon": lambda maps: lx.acquire_xenon(maps, SCANNER, noise_seed=None),
}  # fmt: skip


@pytest.mark.parametrize("name", NUCLEI)
def test_every_other_nucleus_refuses_the_same_maps(name):
    maps, run = uniform("white_matter"), NUCLEI[name]
    with pytest.raises(ValueError, match=f"{name}: flowing blood is not served"):
        run(replace(maps, flow=object()))
    with pytest.raises(ValueError, match=f"{name}: these are the maps of 129Xe already"):
        run(XENON.pool(maps, 1.0, t1_ms=1.0, t2_ms=1.0))
    for several in (slab([maps, maps]), [maps, maps]):
        with pytest.raises(ValueError, match=f"{name}: needs the TissueMaps of one slice"):
            run(several)


def test_layers_and_heights():
    drawn = uniform("white_matter")
    a, b = (replace(drawn, record={"slice_z_mm": z}) for z in (None, 7.0))
    assert [len(sl.layers_of(m, "x")) for m in (a, [a, b], slab([a, b]))] == [1, 2, 2]
    assert sl.slice_heights([b], None, "x") == [7.0] and sl.slice_heights([a, b], (1, 2), "x") == [
        1.0,
        2.0,
    ]
    at = sl.stack_positions([a, b], (1.0, 2.0), "x")
    assert at.shape == (3, 2, *a.pd.shape) and at[2].amax((1, 2)).tolist() == [1.0, 2.0]
    for make, match in (
        (lambda: sl.layers_of([], "x"), "x: needs the TissueMaps of a slice, a Slab or a sequence"),
        (lambda: sl.slice_heights([a], None, "x"), "x: the maps hold no slice_z_mm"),
        (lambda: sl.slice_heights([a, b], 1.0, "x"), "x: 1 heights for 2 slices"),
    ):
        with pytest.raises(ValueError, match=match):
            make()


def test_a_pool_takes_numbers_and_tensors():
    maps = uniform("white_matter")
    number = CARBON.pool(maps, 0.5, t1_ms=30.0, t2_ms=20.0, ppm=2.0)
    full = CARBON.pool(maps, 0.5 * torch.ones_like(maps.pd), t1_ms=torch.full_like(maps.pd, 30.0),
                       t2_ms=torch.full_like(maps.pd, 20.0), ppm=torch.full_like(maps.pd, 2.0))  # fmt: skip
    assert all(torch.equal(getattr(number, k), getattr(full, k)) for k in ("t1_ms", "t2_ms", "ppm"))
    assert float(number.adc.abs().max()) == 0 and number.r2_prime is None


def test_seeds_of_the_parts():
    assert scan_seed(None, "a", 1) is None
    assert len({scan_seed(s, n, i) for s in (1, 2) for n in "ab" for i in (0, 1)}) == 8
