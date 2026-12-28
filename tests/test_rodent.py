"""Mouse and rat: volumes and relaxation of the literature, and T1 and T2 back from played spin echoes."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import rodent as ro
from spectramr_io.rodent_tissue import TISSUES, rodent_tissue
from test_spectroscopy import DEVICES

N = 48
WHERE = {
    ("mouse", "brain"): (20.0, 0.0, ("cortical_grey", "cerebellum_brainstem", "deep_grey")),
    ("rat", "trunk"): (48.0, -16.0, ("muscle", "myocardium")),
}


def scan(case, device, noise_seed=None, field_t=9.4):
    fov, z, tissues = WHERE[case]
    maps = ro.render_rodent(ro.RodentSpec(*case), matrix=N, fov_mm=fov, field_t=field_t, z_mm=z, slice_mm=1.0, device=device)  # fmt: skip
    scanner = ro.rodent_scanner(field_t, case[0], coil_seed=1)
    return maps, tissues, ro.measure_relaxation(maps, scanner, matrix=N, noise_seed=noise_seed)


def whole(maps, tissue):
    """Voxels that hold ``tissue`` alone."""
    own = (maps.labels == maps.label_names.index(tissue)).float()[None, None]
    return torch.nn.functional.avg_pool2d(own, maps.oversample)[0, 0] > 0.99


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(WHERE))
def test_relaxation_comes_back(case, device):
    maps, tissues, clean = scan(case, device)
    noisy = scan(case, device, 3)[2]
    t1, t2 = ro.fit_relaxation(clean)
    for tissue in tissues:
        at = whole(maps, tissue)
        assert int(at.sum()) >= 18, tissue
        want, _ = rodent_tissue(tissue, case[0], 9.4)
        assert float(t1[at].median()) == pytest.approx(want.t1_ms, rel=0.04), tissue
        assert float(t2[at].median()) == pytest.approx(want.t2_ms, rel=0.04), tissue
        # The mean signal of a region; 18 voxels of cortex spread its T1 by 5 %.
        mean = ro.fit_relaxation(noisy, region=at)
        assert float(mean[0]) == pytest.approx(want.t1_ms, rel=0.15), tissue
        assert float(mean[1]) == pytest.approx(want.t2_ms, rel=0.15), tissue


def test_the_same_seed_gives_the_same_scan():
    a, b, c = (scan(("mouse", "brain"), "cpu", s)[2].kspace for s in (3, 3, 4))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_a_matrix_of_two_sides():
    spec, scanner = ro.RodentSpec(), ro.rodent_scanner(9.4, coil_seed=1)
    maps = ro.render_rodent(spec, matrix=(24, 32), fov_mm=(15.0, 20.0), field_t=9.4)
    square = ro.render_rodent(spec, matrix=32, fov_mm=20.0, field_t=9.4)
    assert maps.pd.shape == (48, 64) and torch.equal(maps.labels, square.labels[8:-8])
    out = ro.measure_relaxation(maps, scanner, matrix=(24, 32), noise_seed=None)
    assert (
        out.kspace.shape == (7, 4, 24, 32)
        and out.simulated
        and out.record["patient"] is maps.record
    )
    assert ro.fit_relaxation(out)[0].shape == (24, 32)


def test_volumes_of_the_mouse_brain():
    want = {"cortical_grey": 99.4, "hippocampus": 29.2, "deep_grey": 37.3}
    for tissue, volume in want.items():
        assert ro.volume_mm3(ro.RodentSpec(), tissue) == pytest.approx(volume, rel=0.03), tissue
    rat = ro.volume_mm3(ro.RodentSpec("rat"), "hippocampus")
    assert rat / ro.volume_mm3(ro.RodentSpec(), "hippocampus") == pytest.approx(1.6**3)


def test_cells_lie_where_the_scanner_has_them():
    """The mirror line of the brain is the line x = 0 of ``scanner_fields.positions``."""
    from spectramr_io.scanner_fields import positions

    maps = ro.render_rodent(ro.RodentSpec(), matrix=N, fov_mm=20.0, field_t=9.4)
    x = positions(tuple(maps.pd.shape), (N, N), maps.fov_mm)[0]
    inside = maps.pd > 0
    assert float(x[inside].min()) == pytest.approx(-float(x[inside].max()), abs=1e-9)


def test_field_and_status():
    low, high = (rodent_tissue("cortical_grey", "mouse", b)[0] for b in (7.0, 11.7))
    assert low.t1_ms < TISSUES["cortical_grey"].t1_ms < high.t1_ms and low.t2_ms > high.t2_ms
    assert rodent_tissue("myocardium", "rat", 9.4)[1] == "source"
    assert rodent_tissue("myocardium", "rat", 7.0)[1] == "assumption"
    a, b = (ro.RodentSpec(seed=s, size_cv=0.05).length() for s in (1, 2))
    assert a != b and ro.RodentSpec(seed=1).length() == 1.0


def test_refusals():
    kw: dict[str, Any] = {"matrix": 32, "fov_mm": 20.0}
    for make, match in (
        (lambda: ro.RodentSpec("hamster"), "species is one of"),
        (lambda: ro.RodentSpec(region="tail"), "region is one of"),
        (lambda: ro.render_rodent(ro.RodentSpec(), field_t=3.0, **kw), "serves 7.0 to"),
        (lambda: ro.render_rodent(ro.RodentSpec(), field_t=9.4, z_mm=60.0, **kw), "outside the animal"),
        (lambda: ro.volume_mm3(ro.RodentSpec(), "stone"), "unknown tissue"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()
