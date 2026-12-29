"""Details, implants, plaques and fibres on the breast, the spine, the neck, the shoulder and a pregnancy: served,
or refused by name."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io.implant_shapes import implant
from spectramr_io.metal_implant import with_implant
from spectramr_io.patient_susceptibility import B0
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_dephasing import with_r2_prime
from spectramr_io.tissue_fibres import fibre_pools
from spectramr_io.vessel_anatomy import carotid_net
from spectramr_io.vessel_disease import Plaque, paint_diseased_net
from spectramr_io.vessel_flow import Jet

#: Where an implant would lie: the pectoral muscle, L3, a lobe of the thyroid, the head of the humerus, the spine.
PLACES = {
    "breast": (60.0, -25.0, 0.0),
    "lumbar_spine": (-12.0, 0.0, 0.0),
    "neck": (18.0, -26.0, 0.0),
    "shoulder": (12.0, -4.0, 0.0),
    "fetus": (0.0, 78.0, 0.0),
    "hip": (89.0, 0.0, 0.0),
}


def spec(anatomy, **kw):
    return pt.PatientSpec(anatomy, "healthy", 1, **kw)


@pytest.mark.parametrize("anatomy", PLACES)
def test_a_detail_of_another_anatomy_is_refused_by_name(anatomy):
    owners: dict[str, list[str]] = {}
    for detail, of in pt.list_details():
        owners.setdefault(detail, []).append(of)
    for detail, of in owners.items():
        if anatomy in of:
            continue
        with pytest.raises(ValueError, match=f"'{detail}' belongs to anatomy .*'{of[-1]}'"):
            render(spec(anatomy, details=(detail,)))


@pytest.mark.parametrize("anatomy", PLACES)
def test_a_screw_leaves_a_void_and_bends_the_field_of_every_anatomy(anatomy):
    maps = render(spec(anatomy))
    got = with_implant(maps, implant("screw", PLACES[anatomy], metal="titanium"))
    metal = got.maps.labels == got.maps.label_names.index("metal")
    assert metal.any() and not got.maps.pd[metal].any()
    assert torch.equal(got.maps.labels[~metal], maps.labels[~metal])
    assert got.maps.record["implants"][0]["b0"] == list(B0[anatomy])
    field = got.maps.b0_hz
    assert field is not None and bool(field.isfinite().all()) and float(field.abs().max()) > 100


def test_a_carotid_of_the_neck_takes_a_plaque():
    layers = render_volume(
        spec("neck"), matrix=192, fov_mm=192.0, slices=24, slice_mm=1.0, field_t=3.0, oversample=2
    )
    x, y, _ = layers[0].record["vessels"]["carotid_left"]
    net = carotid_net(
        (x, y, 0.0), turn_deg=90.0, jets=(Jet("common", 0.4, centre_mm=54.0, length_mm=8.0),)
    )
    got = paint_diseased_net(
        layers, "carotid_left", net, plaques={"common": Plaque()}, replaces=("carotid_left",)
    )
    said = got[0].record["vessel_diseases"]["carotid_left"]["common_plaque"]
    assert sum(said["volume_mm3"].values()) > 5
    assert any(bool(m.lesion.any()) for m in got)
    assert "carotid_right" in got[0].record["vessels"]


def test_fibres_follow_the_brain_alone():
    with pytest.raises(ValueError, match="need a slice of a brain"):
        fibre_pools(render(spec("neck")))


@pytest.mark.parametrize("pathology", ["ligament_tear", "meniscus_tear"])
def test_dephasing_serves_the_tears_of_a_knee(pathology):
    maps = render(pt.PatientSpec("knee", pathology, 1), matrix=160)
    with_r2_prime(maps)
