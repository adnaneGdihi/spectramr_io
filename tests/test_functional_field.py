"""The off-resonance of a head that moves: its own tissue makes it, so it goes along. SIMULATED."""

import math

import numpy as np
import pytest
import torch
from spectramr_io import functional_series as series_module
from spectramr_io import patient_twin as pt
from spectramr_io.fat_pulse import FatPulse
from spectramr_io.functional_noise import PhysiologicalNoise, draw_noise
from spectramr_io.functional_nuisance import HeadMotion, Nuisance
from spectramr_io.functional_paradigm import Events
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.patient_susceptibility import volume_b0
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
SIZE = {"matrix": 32, "fov_mm": 224.0, "slices": 1, "slice_mm": 5.0, "field_t": 3.0}
PATIENT = pt.PatientSpec("brain", "healthy", 3)
QUIET = FunctionalSpec(Events((0.0,), (1.0,)), 1, radius_mm=15, amplitude_per_s=1e-9)
POSES = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, -0.2, 0.0]])


def moved(device, monkeypatch, poses=POSES, nuisance=None, shift_hz=0.0, errors=None, **kw):
    maps = render_volume(PATIENT, **SIZE, device=device)
    b0 = volume_b0(PATIENT, **SIZE, device=device) + shift_hz
    monkeypatch.setattr(series_module, "draw_poses", lambda *a: poses.copy())
    return functional_series(
        maps, ScannerCondition(3.0, n_coils=1, coil_seed=1, b0_hz=b0, errors=errors),
        FunctionalProtocol(len(poses), matrix=(32, 32), tr_s=2.0, te_ms=30.0, dwell_us=8.0), QUIET,
        nuisance=nuisance or Nuisance(motion=HeadMotion()), noise_seed=None, **kw,
    )  # fmt: skip


def images(kspace):
    return torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=(-2, -1)), norm="ortho").abs()


def apart(out):
    """The largest difference of each volume from the first one shifted by the shift theorem."""
    k = torch.arange(32, device=out.kspace.device) - 16
    want = [
        out.kspace[0] * torch.exp(-2j * math.pi * (k * x + k[:, None] * y) / 224.0)
        for x, y, _ in POSES
    ]
    want = images(torch.stack(want))
    return float((images(out.kspace) - want).abs().max() / want.max())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["shared", "tissues", "cells"])
def test_a_shifted_head_gives_the_shifted_image(device, method, monkeypatch):
    """The coil is nearly even, so the image moves and does not change, distortion and all."""
    assert apart(moved(device, monkeypatch, method=method)) < 4e-3


@pytest.mark.parametrize("device", DEVICES)
def test_a_field_left_in_place_changes_the_image(device, monkeypatch):
    assert apart(moved(device, monkeypatch, field="scanner")) > 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_a_still_head_does_not_care(device, monkeypatch):
    a, b = (moved(device, monkeypatch, 0 * POSES, field=f) for f in ("head", "scanner"))
    assert torch.equal(torch.view_as_real(a.kspace), torch.view_as_real(b.kspace))
    assert (a.record["field"], b.record["field"]) == ("head", "scanner")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("shift_hz", "share"), [(0.0, 0.0), (-300.0, 1.0), (500.0, 1.0)])
def test_the_volume_at_rest_of_a_moving_head_is_that_of_a_still_one(
    device, shift_hz, share, monkeypatch
):
    """The sign and the size of the field, and that fat is what has its shift: water at -2.3 ppm of field
    stays, fat at +3.9 ppm goes."""
    errors = ScannerErrors(fat_suppression=share)
    of = {f: moved(device, monkeypatch, shift_hz=shift_hz, errors=errors, field=f).kspace[0]
          for f in ("head", "scanner")}  # fmt: skip
    assert (of["head"] - of["scanner"]).abs().max() < 1e-4 * of["scanner"].abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_a_fat_pulse_is_the_same_by_every_method(device, monkeypatch):
    errors = ScannerErrors(fat_suppression=FatPulse(every_ms=70.0))
    of = {
        m: moved(device, monkeypatch, errors=errors, method=m).kspace for m in ("shared", "cells")
    }
    assert (of["shared"] - of["cells"]).norm() < 5e-3 * of["cells"].norm()
    assert (of["shared"] - moved(device, monkeypatch).kspace).norm() > 0.02 * of["cells"].norm()
    with pytest.raises(ValueError, match="needs method="):
        moved(device, monkeypatch, errors=errors, field="scanner")


def test_an_unknown_field_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="field must be one of .*'patient'"):
        moved("cpu", monkeypatch, field="patient")


def test_a_number_stays_with_the_scanner(monkeypatch):
    maps = render_volume(PATIENT, **SIZE)
    out = [
        functional_series(
            maps, ScannerCondition(3.0, n_coils=1, coil_seed=1, b0_hz=40.0),
            FunctionalProtocol(2, matrix=(32, 32), tr_s=2.0, te_ms=30.0, dwell_us=8.0), QUIET,
            nuisance=Nuisance(motion=HeadMotion(walk_mm=0.5), seed=2), noise_seed=None, field=f,
        ).kspace
        for f in ("head", "scanner")
    ]  # fmt: skip
    assert torch.equal(*(torch.view_as_real(k) for k in out))


@pytest.mark.parametrize("device", DEVICES)
def test_breath_and_heart_average_out_over_a_region_and_the_slow_part_does_not(device):
    """10.1016/j.mri.2009.02.004: the cycles are negligible in the mean of a region."""
    size = {**SIZE, "slices": 7, "slice_mm": 4.0}
    maps = render_volume(PATIENT, **size, device=device)
    heights = [4.0 * i for i in range(7)]

    def left(seed, **kw):
        """Of the slow part and of the cycles: the variance of the mean of a cube of 28 mm over that of
        a cell."""
        noise = PhysiologicalNoise(ratio=0.01, patient_spread=0.0, **kw)
        w = draw_noise(noise, maps, heights, np.zeros((1, 7)), seed).weights
        h = w.shape[-1]
        part = w[..., h // 2 - 4 : h // 2 + 4, h // 2 - 4 : h // 2 + 4]
        ratio = part.mean((1, 2, 3)).square(), part.square().mean((1, 2, 3))
        return torch.stack([torch.stack([r[:3].sum(), r[3:].sum()]) for r in ratio])

    def mean(**kw):
        top, low = torch.stack([left(s, **kw) for s in range(12)]).sum(0)
        return (top / low).tolist()

    def expected(length, side=28.0):
        """Of a Gaussian correlation of that length, over a cube."""
        d = np.abs(np.subtract.outer(*[np.linspace(0, side, 200)] * 2))
        return np.exp(-(d**2) / (2 * length**2)).mean() ** 3

    slow, cycles = mean()
    assert expected(5.0) == pytest.approx(0.057, abs=0.002)
    assert cycles == pytest.approx(expected(5.0), rel=0.4)
    assert slow == pytest.approx(expected(25.0), rel=0.4)
    assert mean(cycle_length_mm=25.0)[1] == pytest.approx(expected(25.0), rel=0.4)


def test_products_of_single_precision_are_exact(monkeypatch):
    """A training may allow TF32 or autocast to float16: neither reaches a product of a series."""
    true, seen = torch.einsum, []

    def watched(rule, *of):
        if any(t.dtype in (torch.float32, torch.complex64) for t in of):
            seen.append((torch.backends.cuda.matmul.allow_tf32, torch.is_autocast_enabled("cpu")))
        return true(rule, *of)

    from spectramr_io import functional_basis, functional_noise, functional_regions

    courses, times, masks = (
        torch.rand(4, 16, 2).double(),
        torch.rand(16).double(),
        torch.rand(2, 1, 8, 8) > 0.5,
    )
    basis = torch.randn(3, 2, 16, dtype=torch.complex64)
    draw = functional_noise.NoiseDraw(
        torch.rand(2, 1, 8, 8), np.zeros((3, 2)), (True, False), (0.1, 0.2), 0.03, {}
    )
    layer = type("Layer", (), {"pd": torch.rand(8, 8), "oversample": 2})
    call = lambda: (  # noqa: E731
        functional_basis.frames(basis, courses, times, [2, 3]),
        draw.ratio_map([layer], 0.04),
        functional_regions.truth_maps(masks, (1.0, 2.0), 2)["amplitude_per_s"],
    )
    plain = call()
    monkeypatch.setattr(torch, "einsum", watched)
    flags = torch.backends.cuda.matmul
    before, flags.allow_tf32 = flags.allow_tf32, True
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            guarded = call()
        assert flags.allow_tf32
    finally:
        flags.allow_tf32 = before
    assert len(seen) == 3 and not any(a or b for a, b in seen)
    assert all(torch.equal(a, b) for a, b in zip(plain, guarded, strict=True))
