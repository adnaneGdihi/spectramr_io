"""The bolus against the central volume theorem and a direct integration, and its scans against the closed-form loss
of a gradient and a spin echo."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io.first_pass import (
    CBV,
    DENSITY,
    HAEMATOCRIT,
    R2_SHARE,
    R2_STAR,
    RESIDUES,
    Bolus,
    first_pass,
)
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_dephasing import with_r2_prime
from spectramr_io.tissue_flow import CBF
from spectramr_io.tissue_maps import slab
from spectramr_io.tissue_ops import tissue_mask

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=NEEDS)]
RATIO = DENSITY * (1 - HAEMATOCRIT[1]) / (1 - HAEMATOCRIT[0])


def brain(pathology="healthy", device="cpu", **kw):
    return render(pt.PatientSpec("brain", pathology, 3), device=device, **kw)


def test_the_input_holds_the_dose():
    bolus, t = Bolus(dose=0.1, weight_kg=60.0, output_l_min=5.0), np.arange(0, 120, 0.01)
    c = bolus.arterial(t)
    assert c.sum() * 0.01 == pytest.approx(6.0 / (5.0 / 60.0), rel=1e-6)
    assert t[c.argmax()] == pytest.approx(10.0 + 4.5, abs=0.011) and c[t < 10].max() == 0


@pytest.mark.parametrize("residue", sorted(RESIDUES))
def test_the_central_volume_theorem(residue):
    """The area of the tissue curve is that of the input times CBV; its first moment is later by the arrival and, for
    each residue function, by the mean of ``R`` over ``R``'s area."""
    t = np.arange(0.0, 240.0, 0.25)
    out = first_pass(brain(), t, residue=residue)
    area = Bolus().area
    centre = {"exponential": 1.0, "box": 0.5, "triangle": 2 / 3}[residue]
    for name, late in (("cortical_grey", 0.0), ("white_matter", 0.5)):
        c = out.tissue_mmol_l[name]
        assert c.sum() * 0.25 == pytest.approx(area * RATIO * CBV[name] / 100, rel=2e-3)
        mtt = 60 * CBV[name] / CBF[name]
        moment = (c * t).sum() / c.sum()
        assert moment == pytest.approx(10 + 4 * 1.5 + late + centre * mtt, abs=0.02)


def test_the_curves_are_a_direct_integration():
    t = np.array([12.0, 17.0, 30.0])
    out = first_pass(brain("tumour"), t, leakage=True)
    s = np.arange(0.0, 30.0, 1e-3) + 5e-4
    ca = Bolus().arterial(s)
    mtt, kep = 60 * CBV["tumour_rim"] / CBF["tumour_rim"], 0.25 / 60 / 0.3
    for i, at in enumerate(t):
        on = s < at
        inside = (ca * np.exp(-(at - s) / mtt))[on].sum() * 1e-3 * CBF["tumour_rim"] / 6000 * RATIO
        beyond = (ca / 0.55 * np.exp(-(at - s) * kep))[on].sum() * 1e-3 * 0.25 / 60
        assert out.tissue_mmol_l["tumour_rim"][i] == pytest.approx(inside, rel=2e-3)
        assert out.leaked_mmol_l["tumour_rim"][i] == pytest.approx(beyond, rel=2e-3)
    assert not out.leaked_mmol_l["white_matter"].any()


def test_truth_and_the_object_before_the_bolus():
    maps = brain("stroke")
    out = first_pass(maps, [0.0, 9.0, 20.0])
    assert out.series[0] is maps and out.series[1] is maps
    grey, stroke = (tissue_mask(maps, n) for n in ("cortical_grey", "stroke"))
    torch.testing.assert_close(out.mtt_s[grey], torch.full_like(out.mtt_s[grey], 4.0))
    assert float(out.arrival_s[stroke].min()) == 4.0
    flows = out.cbf > 0
    torch.testing.assert_close(out.cbv[flows] * 60 / out.cbf[flows], out.mtt_s[flows])
    assert out.series[2].record["first_pass"]["time_s"] == 20.0
    none = first_pass(maps, [20.0], Bolus(dose=0.0))
    assert none.series[0] is maps


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("start", [None, "published"])
def test_a_scan_loses_what_r2_star_says(device, start):
    """A uniform object of one tissue: the centre of k-space against ``exp(-TE dR2*)`` and ``exp(-TE dR2)``."""
    maps = with_r2_prime(brain(device=device, matrix=16, field_t=1.5), start)
    code = maps.label_names.index("cortical_grey")
    one = torch.ones_like(maps.pd)
    maps = replace(maps, labels=torch.full_like(maps.labels, code), pd=one, t1_ms=one * 900,
                   t2_ms=one * 90, ppm=one * 0, lesion=one * 0)  # fmt: skip
    out = first_pass(maps, [5.0, 16.0])
    unit = ScannerCondition(1.5, n_coils=1, coil_seed=None)
    fall = R2_STAR / 2 * float(out.tissue_mmol_l["cortical_grey"][1])
    assert fall > 2.0
    te = 40.0
    common: Any = {"matrix": (16, 16), "fov_mm": maps.fov_mm, "slice_mm": float(maps.slice_mm)}
    for family, share, more in (
        ("echo_planar", 1.0, {"dwell_us": 5.0}),
        ("spin_echo", R2_SHARE, {"tr_ms": 9000.0, "dummies": 0, "dwell_us": 20.0}),
    ):
        seq = parsed_sequence(family, te_ms=te, **common, **more)
        a, b = (
            play(seq, m, unit, matrix=(16, 16), noise_seed=None, method="tissues")
            .signal.abs()
            .max()
            for m in out.series
        )
        assert float(-torch.log(b / a)) == pytest.approx(share * fall * te * 1e-3, rel=0.02), family


def test_leakage_shortens_t1_where_the_barrier_leaks():
    maps = brain("tumour")
    late = first_pass(maps, [60.0], leakage=True).series[0]
    rim, white = tissue_mask(maps, "tumour_rim"), tissue_mask(maps, "white_matter")
    assert float((late.t1_ms / maps.t1_ms)[rim].max()) < 0.8
    assert torch.equal(late.t1_ms[white], maps.t1_ms[white])
    assert torch.equal(first_pass(maps, [60.0]).series[0].t1_ms, maps.t1_ms)


def test_slabs_and_slices_come_back_and_refusals():
    maps = brain()
    thick = first_pass(slab([maps, maps]), [16.0]).series[0]
    assert len(thick.layers) == 2 and thick.layers[0].r2_prime == thick.r2_prime
    assert thick.r2_prime["cortical_grey"] > 1 and thick.r2_prime["csf"] == 0
    assert len(first_pass([maps, maps], [16.0]).series[0]) == 2
    with pytest.raises(ValueError, match="residue is one of"):
        first_pass(maps, [1.0], residue="gamma")
    with pytest.raises(ValueError, match="times_s"):
        first_pass(maps, [])
    with pytest.raises(ValueError, match="no tissues"):
        first_pass(maps, [1.0], cbf={"grey": 1.0})
    with pytest.raises(ValueError, match="already hold"):
        first_pass(first_pass(maps, [16.0]).series[0], [16.0])
    with pytest.raises(ValueError, match="dose"):
        Bolus(dose=-1.0)
    assert math.isfinite(Bolus().area)


@NEEDS
def test_cuda_matches_the_cpu():
    a, b = (first_pass(brain("tumour", d), [18.0], leakage=True) for d in ("cpu", "cuda"))
    for name in ("t1_ms", "t2_ms"):
        torch.testing.assert_close(getattr(a.series[0], name), getattr(b.series[0], name).cpu())
    assert b.cbv.is_cuda and a.series[0].r2_prime == b.series[0].r2_prime
