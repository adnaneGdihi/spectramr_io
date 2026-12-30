"""Phosphorus spectra: Ernst's steady state, widths and shifts at 7 T, and what is refused."""

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import phosphorus as ph
from spectramr_io import spectroscopy as sp
from spectramr_io.deuterium import DeuteriumPulse
from spectramr_io.metabolites import TISSUES, tissue_metabolites
from spectramr_io.nuclei import WATER_PROTONS_MM
from spectramr_io.scanner_twin import ScannerCondition
from test_spectroscopy import BOX, DEVICES, uniform

SCANNER = ScannerCondition(7.0, 1, coil_seed=None)
ONE = {"white_matter": {**dict.fromkeys(ph.LINES, 0.0), "PCr": 4.37}}


def brain(tissue="white_matter", device="cpu"):
    return replace(uniform(tissue, device), field_t=7.0)


@pytest.mark.parametrize("device", DEVICES)
def test_one_line_in_closed_form(device):
    seq = ph.PulseAcquire(tr_ms=3000.0, samples=256, bandwidth_hz=6000.0, flip_deg=60.0)
    maps = replace(brain(device=device), b0_hz=torch.full((64, 64), 50.0, device=device))
    got = sp.single_voxel(maps, SCANNER, seq, concentrations=ONE, **BOX).signal[0].cpu().numpy()
    t = np.arange(256) / 6000.0
    e1 = math.exp(-3000 / 3390)
    level = math.sin(math.pi / 3) * (1 - e1) / (1 - e1 / 2)
    # gamma^3 of the signal: one power is the receiver's, which the noise carries here.
    level *= 4.37 / WATER_PROTONS_MM * 17.235 / 42.577
    want = level * np.exp(-math.pi * 48.4 * (t + 0.5e-3) + 2j * np.pi * 50 * 17.235 / 42.577 * t)
    np.testing.assert_allclose(got, want, atol=1e-4 * level)


def test_the_spectrum_has_the_lines_of_the_table():
    seq = ph.PulseAcquire(tr_ms=60_000.0, samples=2048, bandwidth_hz=8000.0, delay_ms=0.0)
    out = sp.single_voxel(brain(), SCANNER, seq, **BOX)
    ppm, spectrum = out.spectrum()
    spectrum = spectrum[0].real
    for low, high, at in ((-1.0, 1.0, 0.0), (-4.0, -1.5, -2.52), (-18.0, -14.0, -16.15)):
        part = (ppm > low) & (ppm < high)
        assert float(ppm[part][spectrum[part].argmax()]) == pytest.approx(at, abs=0.1)
    assert out.record["tissues"]["white_matter"]["PCr"]["doi"] == ph.DOI
    assert out.truth["PCr"] == pytest.approx(4.37, rel=1e-5)
    assert out.record["nucleus"] == "31P"


def test_the_default_bandwidth_holds_the_spectrum():
    ppm, spectrum = sp.single_voxel(brain(), SCANNER, ph.PulseAcquire(), **BOX).spectrum()
    part = (ppm > -18.0) & (ppm < -14.0)
    at = float(ppm[part][spectrum[0].real[part].argmax()])
    assert at == pytest.approx(-16.15, abs=0.1)


def test_a_line_that_would_fold_is_refused_by_name():
    narrow = ph.PulseAcquire(bandwidth_hz=2000.0)
    with pytest.raises(ValueError, match="ATP-beta lies 1948 Hz .* folds .* needs more than 38"):
        sp.single_voxel(brain(), SCANNER, narrow, **BOX)
    kept = sp.single_voxel(brain(), SCANNER, narrow, concentrations=ONE, **BOX)
    assert kept.truth["PCr"] == pytest.approx(4.37, rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tissue", ph.BODY)
def test_the_amounts_of_a_body_come_back_from_its_first_sample(tissue, device):
    """Fully relaxed, the first point is the sum of the lines; the ratio of two lines alone is that of the table."""
    seq = ph.PulseAcquire(tr_ms=60_000.0, delay_ms=0.0, samples=64)
    lines, _, amounts = ph.BODY[tissue]
    out = sp.single_voxel(brain(tissue, device), SCANNER, seq, **BOX)
    want = sum(x.mm for x in lines.values()) * ph.PHOSPHORUS.strength / WATER_PROTONS_MM
    assert out.signal[0, 0].real.item() == pytest.approx(want, rel=1e-3)
    assert {row["doi"] for row in out.record["tissues"][tissue].values()} == {amounts}


@pytest.mark.parametrize(
    "anatomy, tissue, pcr_over_atp",
    [("knee", "muscle", 4.02), ("abdomen", "liver", 0.0), ("heart", "myocardium", 1.78)],
)
def test_a_drawn_body_has_its_lines_at_three_tesla(anatomy, tissue, pcr_over_atp):
    """A body is drawn up to 3 T, so its amounts must come back there."""
    from _patient import render
    from spectramr_io.patient_twin import PatientSpec

    maps = render(PatientSpec(anatomy, "healthy", 1), matrix=64, field_t=3.0)
    maps = replace(maps, labels=torch.full_like(maps.labels, maps.label_names.index(tissue)))
    where: dict = {"centre_mm": (0.0, 0.0), "size_mm": (40.0, 40.0), "noise_seed": None}
    three = replace(SCANNER, field_t=3.0)
    out = sp.single_voxel(maps, three, ph.PulseAcquire(samples=512, tr_ms=60_000.0), **where)
    row = out.record["tissues"][tissue]
    assert out.truth.get("PCr", 0.0) / out.truth["ATP-gamma"] == pytest.approx(
        pcr_over_atp, rel=0.01
    )
    assert {v["t1_doi"] for v in row.values()} == {ph.BODY_3T[tissue][1]}
    for name, line in ph.BODY_3T[tissue][0].items():
        seven = ph.BODY[tissue][0][name]
        assert line.mm == seven.mm and line.width_hz < seven.width_hz
        assert row[name]["t1_s"] == line.t1_s
    with pytest.raises(ValueError, match="unknown metabolite"):
        given = {tissue: {"GPE": 1.0, "PE": 1.0, "PCr": 1.0}}
        sp.single_voxel(maps, three, ph.PulseAcquire(), concentrations=given, **where)
    low = replace(maps, field_t=1.5)
    with pytest.raises(ValueError, match=r"measured at 7.0 T and 3.0 T"):
        sp.single_voxel(low, replace(SCANNER, field_t=1.5), ph.PulseAcquire(), **where)


def test_refusals():
    seq = ph.PulseAcquire(samples=16)
    low = replace(brain(), field_t=3.0)
    for make, match in (
        (
            lambda: sp.single_voxel(low, replace(SCANNER, field_t=3.0), seq, **BOX),
            "measured at 7.0 T",
        ),
        (
            lambda: sp.single_voxel(brain("tumour_rim"), SCANNER, seq, **BOX),
            "no metabolites are held for 'tumour_rim'",
        ),
        (
            lambda: sp.single_voxel(
                brain(), SCANNER, seq, concentrations={"white_matter": {"NAA": 1.0}}, **BOX
            ),
            "unknown metabolite",
        ),
        (lambda: ph.PulseAcquire(flip_deg=0.0), "flip_deg"),
    ):
        with pytest.raises(ValueError, match=match):
            make()


@pytest.mark.parametrize("field_t", [3.0, 7.0])
@pytest.mark.parametrize("tissue", ["blood", "cartilage", "fat", "liver", "muscle"])
def test_none_of_a_signal_needs_no_line_at_any_field(tissue, field_t):
    seq, f0 = ph.PulseAcquire(), ph.PHOSPHORUS.gamma_mhz_t * field_t
    held = {n: x.mm for n, x in (ph.BODY.get(tissue, ({},))[0]).items()}
    for name in ph.LINES:
        given = {tissue: {name: 0.0}}
        lines = {p.name: p.mm for p in seq.pools(tissue, f0, given)}
        assert lines == {n: 0.0 if n == name else mm for n, mm in held.items()}
        assert set(seq.note(tissue, f0, given)) == set(held)
    assert {p.name for p in seq.pools(tissue, f0, {tissue: {}})} == set(held)
    with pytest.raises(ValueError, match="unknown metabolite 'NAA'"):
        seq.pools(tissue, f0, {tissue: {"NAA": 0.0}})


def test_some_of_a_signal_without_a_line_is_refused_at_three_tesla_alone():
    seq, given = ph.PulseAcquire(), {"liver": {"PCr": 1.0}}
    with pytest.raises(ValueError, match="unknown metabolite 'PCr' of 'liver' at 3 T"):
        seq.pools("liver", ph.PHOSPHORUS.gamma_mhz_t * 3.0, given)
    seven = seq.pools("liver", ph.PHOSPHORUS.gamma_mhz_t * 7.0, given)
    assert {p.name: p.mm for p in seven}["PCr"] == 1.0


def test_none_of_a_signal_that_a_tissue_does_not_hold_is_no_line_of_any_nucleus():
    none = {"blood": {"Glc": 0.0}}
    assert not DeuteriumPulse().held("blood", none)
    assert DeuteriumPulse().pools("blood", 20.0, none) == []
    assert not tissue_metabolites("blood", {"blood": {"Lac": 0.0}})
    # An own signal set to 0 stays in the record.
    name = next(iter(TISSUES["white_matter"]))
    assert tissue_metabolites("white_matter", {"white_matter": {name: 0.0}})[name].mm == 0.0
