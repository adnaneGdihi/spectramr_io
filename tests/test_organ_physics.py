"""Sodium, spectra, spin lock and published values on the later anatomies, details and named nuclei: a value of
their own or a refusal that names the tissue, and waveforms of a net that has a sac and a plaque."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io import spectroscopy as sp
from spectramr_io import vessel_disease as vd
from spectramr_io.body_metabolites import BODY, BODY_EMPTY
from spectramr_io.brain_iron import with_iron
from spectramr_io.net_volume import paint_nets
from spectramr_io.patient_volume import render_volume
from spectramr_io.phosphorus import FIELD_T, PulseAcquire
from spectramr_io.published_values import with_published
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sodium import sodium_pools
from spectramr_io.t1rho import SpinLock, _t1rho
from spectramr_io.tissue_ops import MAP_NAMES
from spectramr_io.vessel_anatomy import aortic_net
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_volume import vessel_flow

#: A tissue of each anatomy that none of the tables hold.
NEW = {
    "breast": "fibroglandular",
    "lumbar_spine": "nucleus_pulposus",
    "neck": "thyroid",
    "shoulder": "tendon",
    "fetus": "placenta",
}


def spec(anatomy, pathology="healthy", **kw):
    return pt.PatientSpec(anatomy, pathology, 1, **kw)


def spectrum(maps, field_t=3.0, sequence=None):
    size = tuple(0.9 * f for f in maps.fov_mm)
    return sp.single_voxel(
        maps, ScannerCondition(field_t, 1, coil_seed=None), sequence or sp.Press(samples=16),
        centre_mm=(0.0, 0.0), size_mm=size, noise_seed=None,
    )  # fmt: skip


@pytest.mark.parametrize("anatomy", NEW)
def test_a_tissue_without_a_value_is_refused_by_name(anatomy):
    maps = render(spec(anatomy), matrix=64)
    tissue = NEW[anatomy]
    assert bool((maps.labels == maps.label_names.index(tissue)).any())
    with pytest.raises(ValueError, match=rf"sodium: no concentration is held for .*\b{tissue}\b"):
        sodium_pools(maps)
    with pytest.raises(ValueError, match=rf"t1rho: nothing was measured .*\b{tissue}\b"):
        _t1rho(maps, SpinLock(40.0), {})
    one = replace(maps, labels=torch.full_like(maps.labels, maps.label_names.index(tissue)))
    # Protons are served since ``body_metabolites``: a tissue has its rows there or is named as empty.
    held = BODY[tissue][0] if tissue in BODY else {}
    assert held or tissue in BODY_EMPTY
    assert set(spectrum(one).record["tissues"].get(tissue, {})) == set(held)
    with pytest.raises(ValueError, match=f"phosphorus: no metabolites are held for '{tissue}'"):
        spectrum(replace(one, field_t=FIELD_T), FIELD_T, PulseAcquire(samples=16))


@pytest.mark.parametrize("anatomy", NEW)
def test_published_values_change_only_the_tissues_they_name(anatomy):
    maps = render(spec(anatomy), matrix=64)
    got = with_published(maps)
    changed = {row["tissue"] for row in got.record["published"]}
    here = {maps.label_names[i] for i in maps.labels.unique().tolist()}
    # The placenta has a published ADC, the other new tissues none.
    assert changed <= here and (NEW[anatomy] in changed) == (anatomy == "fetus")
    same = torch.tensor([n not in changed for n in maps.label_names])[maps.labels.long()]
    for name in MAP_NAMES:
        assert torch.equal(getattr(got, name)[same], getattr(maps, name)[same]), name


def test_a_named_nucleus_has_the_sodium_the_spectra_and_the_lock_of_deep_grey_matter():
    maps = render(spec("brain"), matrix=64)
    iron = with_iron(maps)
    assert not torch.equal(iron.labels, maps.labels)
    for a, b in zip(sodium_pools(maps), sodium_pools(iron), strict=True):
        assert torch.equal(a.pd, b.pd)
    assert torch.equal(_t1rho(maps, SpinLock(40.0), {})[0], _t1rho(iron, SpinLock(40.0), {})[0])
    # The iron itself shortens T2 of the water alone.
    assert spectrum(iron).truth["NAA"] == pytest.approx(spectrum(maps).truth["NAA"])


def test_an_aorta_with_waves_takes_a_sac_and_a_plaque():
    net = aortic_net(jets=(Jet("aorta", 0.4, centre_mm=180.0, length_mm=40.0),))
    ill = vd.with_aneurysm(
        net, "aorta", at_mm=60.0, direction=(0.0, -1.0, 0.0), dome_mm=14.0, neck_mm=8.0
    )
    assert ill.waves == net.waves
    layers = render_volume(
        spec("abdomen"),
        matrix=128,
        fov_mm=360.0,
        slices=60,
        slice_mm=2.5,
        field_t=3.0,
        oversample=2,
    )
    got = vd.paint_diseased_net(
        layers, "aorta", ill, plaques={"aorta": vd.Plaque()}, replaces=("aorta",)
    )
    assert {"aorta_sac", "aorta_plaque"} <= set(got[0].record["vessel_diseases"]["aorta"])
    plain = paint_nets(layers, {"aorta": net}, replaces=("aorta",))
    ill_at, at = (vessel_flow(v, frames=4).record["nets"]["aorta"] for v in (got, plain))
    for name in ("coeliac", "mesenteric", "renal_right"):
        assert ill_at["carries"][name] == pytest.approx(at["carries"][name], rel=0.02), name
        assert ill_at["systolic_cm_s"][name] == pytest.approx(at["systolic_cm_s"][name], rel=0.05)
    assert at["systolic_cm_s"]["renal_right"] == pytest.approx(141.0, abs=8.0)
