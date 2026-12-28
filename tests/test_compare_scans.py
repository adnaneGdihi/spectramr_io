"""The comparison figures against closed forms and against images whose errors were put in."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from _measured_helpers import FOV, N, image_of, spin_echo
from spectramr_io.compare_geometry import distortion, find_discs
from spectramr_io.compare_image import (
    contrast_deviation,
    ghost_level,
    histogram_distance,
    phase_figures,
    region_medians,
    spectrum_bands,
)  # fmt: skip
from spectramr_io.compare_noise import noise_figures, received_snr0, repeat_snr
from spectramr_io.compare_table import Comparison, Figure
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.vial_phantom import Vial, disc_labels, vial_phantom

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _noise(shape, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex128, generator=g).to(device) * math.sqrt(2.0)


def _disc(size, centre, radius, sigma, *, field=100.0, inside=1.0, outside=0.2, device="cpu"):
    at = (torch.arange(size, dtype=torch.float64, device=device) - size // 2) * field / size
    away = torch.hypot(at[:, None] - centre[0], at[None] - centre[1]) - radius
    return outside + (inside - outside) * 0.5 * torch.erfc(away / (math.sqrt(2.0) * sigma))


# Noise -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_white_noise_has_its_level_and_no_structure(device):
    figures = noise_figures(3.0 * _noise((2, 100, 500), device=device))
    assert figures.count == 50_000
    assert figures.std == pytest.approx((3.0, 3.0), rel=0.01)
    assert figures.imbalance == pytest.approx(1.0, abs=0.02)
    assert max(figures.mean, figures.cross, figures.coupling, *figures.lag) < 0.02
    assert abs(figures.excess_kurtosis) < 0.05


def test_each_fault_of_the_noise_shows_in_its_own_figure():
    x = _noise((2, 100, 500))
    mixed = torch.stack([x[0], 0.6 * x[0] + 0.8 * x[1]])
    assert abs(noise_figures(mixed).correlation[0, 1]) == pytest.approx(0.6, abs=0.02)
    assert noise_figures(mixed).coupling == pytest.approx(0.6, abs=0.02)
    coloured = (x[..., 1:] + x[..., :-1]) / math.sqrt(2.0)
    assert noise_figures(coloured).lag[:2] == pytest.approx((0.5, 0.0), abs=0.02)
    assert noise_figures(torch.complex(2.0 * x.real, x.imag)).imbalance == pytest.approx(
        2.0, rel=0.02
    )
    assert noise_figures(torch.complex(x.real, x.real + x.imag)).cross == pytest.approx(
        math.sqrt(0.5), abs=0.02
    )
    spiky = x.clone()
    spiky[..., ::50] *= 10.0
    assert noise_figures(spiky).excess_kurtosis > 5.0
    assert noise_figures(x + 1.0).mean == pytest.approx(1.0, abs=0.02)


def test_noise_figures_refuse_real_short_and_silent_samples():
    with pytest.raises(ValueError, match="complex"):
        noise_figures(torch.ones(2, 100))
    with pytest.raises(ValueError, match="short"):
        noise_figures(_noise((2, 3)))
    with pytest.raises(ValueError, match="no noise"):
        noise_figures(torch.zeros(1, 100, dtype=torch.complex64))


@pytest.mark.parametrize("complex_images", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_repeat_snr_finds_the_noise_under_gain_and_phase(complex_images, device):
    labels = torch.ones(200, 200, dtype=torch.uint8, device=device)
    labels[100:] = 2
    signal = torch.where(labels == 1, 50.0, 20.0).to(torch.complex128)
    a = signal + _noise((200, 200), 1, device)
    b = 0.5 * np.exp(0.3j) * (signal + _noise((200, 200), 2, device))
    if not complex_images:
        a, b = a.abs(), b.abs()
    got = repeat_snr(a, b, labels)
    assert got.snr == pytest.approx({1: 50.0, 2: 20.0}, rel=0.02)
    assert got.gain == pytest.approx(2.0, rel=0.01)
    assert got.drift_rad == pytest.approx(-0.3 if complex_images else 0.0, abs=0.01)


def test_received_snr0_gives_a_scan_the_snr_it_was_read_from():
    """The noise of the simulator, not a formula: an SNR put into a scan comes back out of it."""
    bath = Vial("bath", (0.0, 0.0), 80.0, 300.0, 100.0)
    maps = vial_phantom([bath], matrix=(N, N), fov_mm=FOV, slice_mm=5.0, field_t=0.05)
    seq = spin_echo(500.0, 20.0)
    region = disc_labels([(0.0, 0.0)], 60.0, matrix=(N, N), fov_mm=FOV)

    def image(snr0, seed):
        condition = ScannerCondition(0.05, 1, coil_seed=None, snr0=snr0, snr0_field_t=0.05)
        return image_of(scan(seq, maps, condition, noise_seed=seed).kspace[0])

    unit = float(image(1.0, None)[region > 0].abs().mean())
    voxel = 5.0 * FOV[0] * FOV[1] / N**2
    snr0 = received_snr0(40.0, unit, voxel_mm3=voxel, sampled_s=N * N * 4e-6)
    got = repeat_snr(image(snr0, 1), image(snr0, 2), region).snr[1]
    assert got == pytest.approx(40.0, rel=0.05)


def test_repeat_snr_refuses_one_image_twice():
    image = 5.0 + _noise((20, 20))
    with pytest.raises(ValueError, match="same up to a gain"):
        repeat_snr(image, 0.0 + image, torch.ones(20, 20))
    with pytest.raises(ValueError, match="one shape"):
        repeat_snr(image, image[:5], torch.ones(20, 20))


# Images ------------------------------------------------------------------------------------------


def test_contrast_deviation_ignores_the_gain_and_finds_one_wrong_region():
    real = {1: 1.0, 2: 2.0, 3: 4.0}
    each, rms = contrast_deviation(real, {k: 7.0 * v for k, v in real.items()})
    assert rms == pytest.approx(0.0, abs=1e-12) and set(each) == {1, 2, 3}
    each, _ = contrast_deviation(real, {1: 1.0, 2: 2.0, 3: 4.0 * 1.331})
    assert each == pytest.approx({1: 1 / 1.1 - 1, 2: 1 / 1.1 - 1, 3: 0.21})
    with pytest.raises(ValueError, match="same two or more"):
        contrast_deviation(real, {1: 1.0})


@pytest.mark.parametrize("device", DEVICES)
def test_a_ghost_put_in_comes_out_at_its_level(device):
    disc = _disc(128, (0.0, 0.0), 20.0, 0.1, outside=0.0, device=device)
    mask = disc > 0.5
    noise = 0.01 * _noise((128, 128), 3, device)
    clean = disc + noise
    ghosted = clean + 0.05 * torch.roll(disc, 64, 0)
    assert ghost_level(ghosted, mask, axis=0) == pytest.approx(0.05, rel=0.1)
    assert ghost_level(clean, mask, axis=0) < 0.005
    assert ghost_level(ghosted, mask, axis=1) < 0.005
    with pytest.raises(ValueError, match="fills the field"):
        ghost_level(disc, torch.ones_like(mask), axis=0)


def test_histogram_distance_is_the_gap_of_the_quantiles():
    x = torch.linspace(1.0, 3.0, 10_001)
    assert histogram_distance(x, 5.0 * x) == pytest.approx(0.0, abs=1e-6)
    # Uniform on median (1 +- a): the quantiles differ by (a - b) times 2 q - 1, mean size a half.
    assert histogram_distance(x, torch.linspace(1.5, 2.5, 10_001)) == pytest.approx(0.125, rel=0.02)


def test_spectrum_bands_find_a_wave_and_take_the_noise_off():
    at = torch.arange(64, dtype=torch.float64)
    wave = torch.cos(2 * math.pi * 20 * at / 64)[None].expand(64, 64)
    centres, share = spectrum_bands(wave, field_mm=(64.0, 64.0))
    assert centres[0] == pytest.approx(0.5 / 16) and np.argmax(share) == 5
    assert share[5] == pytest.approx(1.0)
    image = wave + 0.5 * _noise((64, 64), 4)
    _, raw = spectrum_bands(image, field_mm=(64.0, 64.0))
    _, clean = spectrum_bands(image, noise_std=0.5, field_mm=(64.0, 64.0))
    assert abs(clean[5] - 1.0) < 0.1 < abs(raw[5] - 1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_phase_figures_of_a_real_image_a_ramp_and_noise(device):
    mask = torch.ones(64, 64, dtype=torch.bool, device=device)
    real = torch.ones(64, 64, dtype=torch.complex64, device=device)
    turned = phase_figures(real * np.exp(0.7j), mask, pixel_mm=(2.0, 2.0))
    assert turned.imaginary == pytest.approx(0.0, abs=1e-6)
    assert turned.slope == pytest.approx((0.0, 0.0), abs=1e-6)
    ramp = torch.exp(1j * 2 * math.pi * 3 * torch.arange(64, device=device) / 64)[None] * real
    figures = phase_figures(ramp, mask, pixel_mm=(2.0, 2.0))
    assert figures.imaginary == pytest.approx(0.5, abs=1e-3)
    assert figures.slope == pytest.approx((0.0, 2 * math.pi * 3 / 64 / 2.0), abs=1e-5)
    rough = torch.exp(0.4j * _noise((64, 64), 5, device).real)
    assert phase_figures(rough, mask, pixel_mm=(2.0, 2.0)).rough == pytest.approx(0.4, rel=0.1)
    with pytest.raises(ValueError, match="complex"):
        phase_figures(real.abs(), mask, pixel_mm=(2.0, 2.0))


def test_region_medians_skip_the_background():
    labels = torch.tensor([[0, 1, 1], [2, 2, 2]])
    image = torch.tensor([[9.0, 1.0, 3.0], [-5.0, 5.0, 5.0]])
    assert region_medians(image, labels) == {1: 2.0, 2: 5.0}


# Geometry ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [(1.0, 0.2), (0.1, 0.9)])
def test_a_disc_is_found_to_a_fraction_of_a_pixel(device, levels):
    image = _disc(100, (12.3, -7.6), 6.4, 0.8, inside=levels[0], outside=levels[1], device=device)
    image = image + 0.01 * _noise((100, 100), 6, device).real
    (disc, none) = find_discs(image, [(13.0, -9.0), (-30.0, 30.0)], 6.0, fov_mm=(100.0, 100.0))
    assert disc is not None and none is None
    assert disc.centre_mm == pytest.approx((12.3, -7.6), abs=0.03)
    assert disc.radius_mm == pytest.approx(6.4, abs=0.03)
    assert disc.edge_mm == pytest.approx(2.5631 * 0.8, rel=0.05)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("level", [0.0, 1.0])
def test_nothing_is_found_in_an_image_without_a_disc(device, level):
    image = torch.full((100, 100), level, device=device)
    assert find_discs(image, [(0.0, 0.0), (20.0, 5.0)], 6.0, fov_mm=(100.0, 100.0)) == [None, None]


@pytest.mark.parametrize("device", DEVICES)
def test_a_place_at_the_edge_leaves_the_other_discs_alone(device):
    # With noise, or a fit to a part of the pixels would be exact as well.
    image = _disc(128, (0.3, 0.4), 8.0, 0.8, field=128.0, device=device)
    image = image + 0.02 * _noise((128, 128), device=device).real
    kw: dict[str, Any] = {"fov_mm": (128.0, 128.0), "window_mm": 11.0}
    (alone,) = find_discs(image, [(0.0, 0.0)], 8.0, **kw)
    beside, _ = find_discs(image, [(0.0, 0.0), (62.0, 62.0)], 8.0, **kw)
    assert alone is not None and beside is not None
    assert alone.centre_mm == pytest.approx((0.3, 0.4), abs=0.1)
    assert (*beside.centre_mm, beside.radius_mm) == pytest.approx(
        (*alone.centre_mm, alone.radius_mm), abs=1e-6
    )


def test_find_discs_refuses_a_window_without_pixels():
    with pytest.raises(ValueError, match="12 pixels"):
        find_discs(torch.ones(10, 10), [(0.0, 0.0)], 3.0, fov_mm=(100.0, 100.0))
    assert find_discs(torch.ones(10, 10), [], 3.0, fov_mm=(100.0, 100.0)) == []


@pytest.mark.parametrize("dims", [2, 3])
def test_distortion_separates_the_pose_from_the_error(dims):
    axes = [np.arange(-2, 3) * 40.0] * dims
    true = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dims)
    a = math.radians(5.0)
    turn = np.eye(dims)
    turn[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    pose = distortion(np.dot(true, turn.T) + 7.0, true)
    assert pose.scale == pytest.approx((1.0,) * dims) and pose.raw_mm == pytest.approx(
        0.0, abs=1e-9
    )
    assert pose.rotation_deg == pytest.approx(5.0) and pose.shift_mm == pytest.approx((7.0,) * dims)
    stretch = np.diag([1.02, 0.99, 1.0][:dims])
    figures = distortion(np.linalg.multi_dot([true, stretch, turn.T]), true)
    assert figures.scale == pytest.approx(tuple(np.diag(stretch)))
    assert figures.rest_mm == pytest.approx(0.0, abs=1e-9) and figures.raw_mm > 0.5
    bent = true.copy()
    bent[:, 0] += 1e-4 * (true[:, 1] ** 2)
    assert distortion(bent, true).rest_mm > 0.1


def test_distortion_refuses_too_few_and_flat_points():
    with pytest.raises(ValueError, match="nothing beside"):
        distortion(np.zeros((3, 2)), np.zeros((3, 2)))
    line = np.stack([np.arange(6.0), np.zeros(6)], 1)
    with pytest.raises(ValueError, match="line or a plane"):
        distortion(line, line)


# Table -------------------------------------------------------------------------------------------


def test_the_status_of_a_figure():
    assert Figure("a", 10.0, 10.5).status == "agrees"
    assert Figure("a", 10.0, 12.0).status == "off"
    assert Figure("a", 10.0, 12.0, spread=1.0).status == "agrees"
    assert Figure("a", -10.0, -12.0).deviation == pytest.approx(-0.2)
    assert Figure("a", 10.0, 10.0, fitted=True).status == "set"
    assert Figure("a", untested="no raw data").status == "not tested"
    assert Figure("a", 0.0, 0.3, kind="difference", tolerance=0.2).status == "off"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({}, "untested"), ({"real": 1.0, "simulated": 1.0, "untested": "x"}, "untested"),
     ({"real": 0.0, "simulated": 1.0}, "ratio"), ({"real": 1.0, "simulated": math.nan}, "finite"),
     ({"untested": "x", "kind": "sum"}, "kind"), ({"untested": "x", "tolerance": 0.0}, "tolerance")],
)  # fmt: skip
def test_a_figure_refuses_what_it_cannot_judge(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Figure("a", **kwargs)


def test_the_table_lists_every_figure_and_the_record_is_plain():
    figures = (Figure("SNR", 10.0, 12.0), Figure("ghost", untested="no raw data"))
    table = Comparison("scanner", "synthetic", "abc", figures)
    text = table.markdown()
    assert "| SNR | 1 | 10 | 12 | +20.0 % | - | off |" in text
    assert "not tested: no raw data" in text
    record = table.record()
    assert record["simulated"] is True and record["figures"][0]["status"] == "off"
    with pytest.raises(ValueError, match="twice"):
        Comparison("s", "d", "v", (figures[0], figures[0]))
