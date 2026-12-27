"""The intravoxel dephasing against plays of the same object at evenly weighted field offsets."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_susceptibility as ps
from spectramr_io import patient_twin as pt
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.sequence_library import write_sequence

N, FOV = 16, 200.0
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 1, coil_seed=None, snr0=50.0)
FAMILIES = {
    "gradient_echo": {"tr_ms": 40.0, "te_ms": 10.0, "flip_deg": 30.0, "dummies": 8},
    "balanced_ssfp": {"tr_ms": 8.0, "flip_deg": 40.0, "dummies": 60},
    "spin_echo": {"tr_ms": 500.0, "te_ms": 30.0, "dummies": 4, "dwell_us": 20.0},
    "echo_planar": {"te_ms": 30.0},
    "fast_spin_echo": {"tr_ms": 1000.0, "te_ms": 32.0, "echo_train": 8, "echo_spacing_ms": 16.0,
                       "dummies": 2},
}  # fmt: skip


def sequence(family):
    text = write_sequence(
        family, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, **FAMILIES[family]
    )
    return read_pulseq(text.encode())


def patient(device="cpu"):
    spec = pt.PatientSpec("heart", "healthy", 1)
    return pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0, device=device)


def offsets(n=24):
    """Gauss-Legendre points and weights of a uniform spread of width 1 about 0."""
    x, w = np.polynomial.legendre.leggauss(n)
    return x / 2, w / 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_spread_is_the_mean_of_plays_at_evenly_spread_offsets(device, family):
    seq, maps = sequence(family), patient(device)
    width = (60.0, 0.0, 0.0), (0.0, 0.0, 90.0)
    kw = {"matrix": (N, N), "noise_seed": None, "min_amplitude": 1e-3}
    for hz in width:
        total = sum(hz)
        x, w = offsets(48 if family == "balanced_ssfp" else 24)
        want = sum(
            wi * play(seq, maps, replace(SCANNER, b0_hz=float(total * xi)), **kw).signal
            for xi, wi in zip(x, w, strict=True)
        )
        spread = torch.zeros((3, *maps.pd.shape), device=maps.pd.device)
        spread += torch.tensor(hz, device=maps.pd.device)[:, None, None]
        got = play(seq, maps, replace(SCANNER, b0_spread_hz=spread), **kw).signal
        base = play(seq, maps, SCANNER, **kw).signal
        scale = float(base.abs().max())
        # A balanced steady state mixes pathways of unlike history, so there it is approximate.
        bound = 1e-2 if family == "balanced_ssfp" else 3e-4
        assert torch.allclose(got, want, rtol=0, atol=bound * scale), (family, hz)
        # A refocused echo loses only while it is read.
        least = 1e-2 if family in ("gradient_echo", "echo_planar", "balanced_ssfp") else 1e-6
        assert float((got - base).abs().max()) > least * scale, "something was lost"


@pytest.mark.parametrize("device", DEVICES)
def test_the_three_axes_multiply_and_the_closed_forms_agree(device):
    seq, maps = sequence("spin_echo"), patient(device)
    spread = torch.zeros((3, *maps.pd.shape), device=maps.pd.device)
    spread += torch.tensor([150.0, 100.0, 200.0], device=maps.pd.device)[:, None, None]
    scanner = replace(SCANNER, b0_spread_hz=spread)
    x, w = offsets(12)
    want = 0.0
    for xi, wi in zip(x, w, strict=True):
        for yi, vi in zip(x, w, strict=True):
            for zi, ui in zip(x, w, strict=True):
                offset = float(150 * xi + 100 * yi + 200 * zi)
                one = scan(seq, maps, replace(SCANNER, b0_hz=offset), noise_seed=None).kspace
                want = want + wi * vi * ui * one
    got = scan(seq, maps, scanner, noise_seed=None).kspace
    base = scan(seq, maps, SCANNER, noise_seed=None).kspace
    scale = float(base.abs().max())
    assert torch.allclose(got, want, rtol=0, atol=1e-3 * scale)
    assert float((got - base).abs().max()) > 5e-5 * scale
    centre = got.shape[-1] // 2
    assert torch.allclose(got[..., centre], base[..., centre], rtol=0, atol=1e-5 * scale)
    torch_closed = scan_volume(
        seq, [maps], scanner, matrix=(1, N, N), slab_mm=8.0, noise_seed=None, ideal_spoiling=True
    ).signal.reshape(got.shape)
    plain = scan_volume(
        seq, [maps], SCANNER, matrix=(1, N, N), slab_mm=8.0, noise_seed=None, ideal_spoiling=True
    ).signal.reshape(got.shape)
    ratio = (torch_closed.abs().sum() / plain.abs().sum()) / (got.abs().sum() / base.abs().sum())
    assert float(ratio) == pytest.approx(1.0, abs=2e-3)


def test_a_linear_field_is_its_gradient_across_a_cell():
    y, x = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
    spread = ps.intravoxel_spread(3.0 * x - 2.0 * y, through_hz=-5.0)
    assert torch.equal(spread[0], torch.full((8, 8), 3.0))
    assert torch.equal(spread[1], torch.full((8, 8), 2.0))
    assert torch.equal(spread[2], torch.full((8, 8), 5.0))


def test_a_patient_s_field_changes_across_the_slice_and_the_offset_picks_the_slice():
    spec = pt.PatientSpec("abdomen", "healthy", 2)
    kw = {"matrix": 64, "fov_mm": 400.0, "field_t": 3.0}
    b0, through = ps.patient_b0_spread(spec, slice_mm=8.0, **kw)
    assert torch.equal(b0, ps.patient_b0(spec, **kw))
    above, below = (ps.patient_b0(spec, offset_mm=s, **kw) for s in (4.0, -4.0))
    assert torch.allclose(through, (above - below).abs())
    assert float(through.max()) > 20.0


@pytest.mark.parametrize("bad", [(3, 4, 4), (2, 32, 32)])
def test_a_spread_of_the_wrong_shape_is_refused(bad):
    scanner = replace(SCANNER, b0_spread_hz=torch.zeros(bad))
    with pytest.raises(ValueError, match="b0_spread_hz"):
        play(sequence("spin_echo"), patient(), scanner, matrix=(N, N), noise_seed=None)
