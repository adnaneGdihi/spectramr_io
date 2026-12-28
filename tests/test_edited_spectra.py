"""Macromolecules, GABA by MEGA-PRESS and the metabolites of the body: signs, amounts and what is refused."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import edited_spectra as ed
from spectramr_io import macromolecules as mm
from spectramr_io import metabolites as met
from spectramr_io import spectroscopy as sp
from spectramr_io.nuclei import WATER_PROTONS_MM
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.spin_systems import SPINS, Edit, press_lines
from test_spectroscopy import BOX, DEVICES, F0, SCANNER, box, brain, only, uniform

GABA = SPINS["GABA"][0]


def around(lines, ppm, half=0.15):
    hz, amount = lines
    return amount[abs(hz / F0 + 4.65 - ppm) < half].sum().real


def test_editing_efficiency_is_near_the_measured_one():
    """Half the difference over two protons: 0.366 to 0.436 on three scanners (10.1016/j.mri.2017.04.013), whose pulses lose some."""
    on, off = (press_lines(GABA, F0, 15.0, 53.0, Edit(p, 60.0)) for p in (1.9, 7.5))
    assert 0.40 < (around(on, 3.01) - around(off, 3.01)) / 4 < 0.52


def test_a_pulse_beside_every_spin_leaves_the_echo_as_it_is():
    for system in (GABA, SPINS["Lac"][0], SPINS["Cr"][0]):
        (hz, a), (same, b) = (press_lines(system, F0, 15.0, 53.0, e) for e in (None, Edit(30.0, 60.0)))  # fmt: skip
        t = np.arange(64) * 5e-4
        turn = [np.exp(2j * np.pi * np.outer(t, x)) @ y for x, y in ((hz, a), (same, b))]
        np.testing.assert_allclose(turn[1], turn[0], atol=5e-3 * abs(turn[0][0]))


def test_crushers_take_away_a_singlet_that_the_pulse_turns():
    """A turn by ``a`` keeps the share ``cos^2(a / 2)`` of what is transverse in its order, and there are two."""
    for offset_hz, share in ((0.0, 1.0), (30.0, 0.5), (60.0, 2.0**-4)):
        edit = Edit(3.027 + offset_hz / F0, 60.0)
        left = press_lines(SPINS["Cr"][0], F0, 15.0, 53.0, edit)[1].sum()
        assert left == pytest.approx(3 * np.cos(np.pi * share / 2) ** 4, abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("broad", [False, True])
def test_gaba_comes_back(device, broad):
    seq = ed.MegaPress(averages=128, linewidth_hz=4.0, macromolecules=broad)
    maps = uniform("cortical_grey", device)
    clean = ed.edited_voxel(maps, SCANNER, seq, **BOX)
    got = ed.fit_edited(clean, seq)
    assert got["GABA"] == pytest.approx(met.GABA_MM["cortical_grey"], rel=0.01)
    assert clean.on.truth["GABA"] == pytest.approx(1.5, rel=1e-5)
    noisy = ed.edited_voxel(maps, SCANNER, seq, **box(noise_seed=3))
    assert ed.fit_edited(noisy, seq)["GABA"] == pytest.approx(1.5, rel=0.15)
    again = ed.edited_voxel(maps, SCANNER, seq, **box(noise_seed=3))
    assert torch.equal(again.on.signal, noisy.on.signal)
    assert not torch.equal(noisy.on.signal - clean.on.signal, noisy.off.signal - clean.off.signal)


def test_gaba_of_a_drawn_head_within_a_tenth():
    seq = ed.MegaPress(averages=64, linewidth_hz=4.0)
    out = ed.edited_voxel(brain(), SCANNER, seq, **BOX)
    assert ed.fit_edited(out, seq)["GABA"] == pytest.approx(out.on.truth["GABA"], rel=0.1)
    assert "GABA" not in sp.single_voxel(brain(), SCANNER, sp.Press(), **BOX).truth


@pytest.mark.parametrize("device", DEVICES)
def test_macromolecules_in_closed_form_and_off_by_default(device):
    seq: dict[str, Any] = {"samples": 512, "linewidth_hz": 1.0}
    maps, none = uniform("white_matter", device), only("Cho", 0.0)
    off = sp.single_voxel(maps, SCANNER, sp.Press(**seq), concentrations=none, **BOX)
    assert not off.signal.any()
    out = sp.single_voxel(maps, SCANNER, sp.Press(macromolecules=True, **seq), concentrations=none, **BOX)  # fmt: skip
    first = sum(line.system.copies * n for line, n in mm.broad_lines("white_matter").values())
    left = float(sp.Press(**seq).left(mm.T1_MS)) * np.exp(-35.0 / mm.T2_MS) / WATER_PROTONS_MM
    # The coupled line has two protons, which TE turns by J.
    assert abs(out.signal[0, 0].item()) == pytest.approx(first * left, rel=0.1)
    assert out.record["tissues"]["white_matter"]["MM0.94"]["status"] == "source"
    assert mm.broad_lines("muscle") == {}


def test_every_label_of_the_five_anatomies_is_served():
    from spectramr_io import _native

    names = _native.patient_labels()
    for tissue in names[names.index("fibroglandular") : names.index("heart_valve")]:
        if tissue != "pancreas":
            for m in met.tissue_metabolites(tissue).values():
                assert m.status in ("source", "assumption")
    assert met.tissue_metabolites("breast_cancer")["Cho"].mm > met.TISSUES["fibroglandular"]["Cho"].mm  # fmt: skip


def test_refusals():
    with pytest.raises(ValueError, match="te2_ms below te1_ms"):
        ed.MegaPress(te1_ms=40.0, te2_ms=28.0)
    with pytest.raises(ValueError, match="edit_width_hz"):
        ed.MegaPress(edit_width_hz=0.0)
    plain: Any = sp.Press()
    with pytest.raises(TypeError, match="MegaPress"):
        ed.edited_voxel(brain(), SCANNER, plain, **BOX)
    high = ScannerCondition(11.7, 1, coil_seed=None)
    with pytest.raises(ValueError, match="folds at bandwidth_hz 2000"):
        sp.single_voxel(replace(uniform(), field_t=11.7), high, sp.Press(), **BOX)
