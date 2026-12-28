"""Pools of crossing fibres against the closed sum of exponentials through ``scan``, the kurtosis fit
that knows nothing of them, and random walks for the restriction."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from _patient import render

torch = pytest.importorskip("torch")

from _twin_helpers import sequence
from spectramr_io import patient_twin as pt
from spectramr_io import restricted_diffusion as rd
from spectramr_io import tissue_fibres as fb
from spectramr_io.diffusion import kurtosis
from spectramr_io.fibre_layout import anatomical_layout
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.tissue_maps import decay_exponent
from spectramr_io.tissue_ops import stack, tissue_mask

UNIT = ScannerCondition(3.0, n_coils=1, coil_seed=None)


def brain(**kw):
    kw = {"matrix": 64, **kw}
    return render(pt.PatientSpec("brain", "healthy", 3), **kw)


def uniform(tissue, matrix=8):
    """One tissue everywhere, so that the ratio of two k-spaces is that of the signals."""
    maps = brain(matrix=matrix)
    ones = torch.ones_like(maps.pd)
    index = maps.label_names.index(tissue)
    return replace(
        maps, t1_ms=ones * 1000, t2_ms=ones * 80, pd=ones, adc=ones * 0.8e-3, ppm=ones * 0,
        labels=torch.full_like(maps.labels, index),
    )  # fmt: skip


def test_a_tensor_of_the_adc_scans_as_the_adc():
    maps = brain(matrix=8)
    zero = torch.zeros_like(maps.adc)
    tensor = torch.stack([maps.adc] * 3 + [zero] * 3)
    seq = sequence(b_value=900.0)
    want = scan(seq, maps, UNIT, noise_seed=None).kspace
    got = scan(seq, replace(maps, diffusion=tensor), UNIT, noise_seed=None).kspace
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6 * float(want.abs().max()))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_scan_adds_the_pools_for_the_direction_of_the_gradient(axis):
    maps = uniform("white_matter")
    micro = fb.Microstructure("synthetic", seed=4, axon_share={"white_matter": 0.55})
    # The same direction everywhere: that of the first cell.
    shares, tensors, *_ = fb._pools(maps, micro)
    shares, tensors = shares[:, :1, :1], tensors[..., :1, :1]
    flat = [replace(maps, pd=len(shares) * s * maps.pd, diffusion=t.expand(6, *maps.pd.shape).contiguous())
            for s, t in zip(shares, tensors, strict=True)]  # fmt: skip
    seq = sequence(b_value=2000.0, b_axis=axis)
    free = replace(maps, diffusion=torch.zeros_like(flat[0].diffusion))
    plain = scan(seq, free, UNIT, noise_seed=None)
    got = sum(scan(seq, m, UNIT, noise_seed=None).kspace for m in flat) / len(flat)
    b = torch.as_tensor(plain.b_tensor)
    want = 0.0
    for s, t in zip(shares.flatten().tolist(), tensors[..., 0, 0].double(), strict=True):
        xx, yy, zz, xy, xz, yz = t.tolist()
        d = torch.tensor([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=torch.float64)
        want += s * math.exp(-float((b * d).sum()))
    ratio = float(got.abs().max() / plain.kspace.abs().max())
    assert ratio == pytest.approx(want, rel=2e-3)


def test_the_pools_hold_the_proton_density_and_the_mean_diffusivity():
    maps = brain()
    pools = fb.fibre_pools(maps)
    assert len(pools.layers) == 6 and pools.record["pools"] == "fibres"
    torch.testing.assert_close(pools.pd, maps.pd, rtol=1e-5, atol=1e-6)
    seen = maps.pd > 0
    torch.testing.assert_close(pools.adc[seen], maps.adc[seen], rtol=1e-4, atol=1e-9)
    truth = fb.fibre_truth(maps)
    torch.testing.assert_close(truth.md, maps.adc, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("populations", [1, 2])
def test_the_truth_is_what_a_kurtosis_fit_finds(populations):
    maps = uniform("white_matter", matrix=2)
    micro = fb.Microstructure("synthetic", seed=11, populations=populations)
    shares, tensors, *_ = fb._pools(maps, micro)
    truth = fb.fibre_truth(maps, micro)
    # Shells so small that the terms beyond b^2 vanish.
    g = np.random.default_rng(0).normal(size=(40, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    b = np.r_[0.0, np.repeat([50.0, 100.0], 20)]
    g = np.r_[[[1.0, 0.0, 0.0]], g]
    series = []
    for bi, gi in zip(b, g, strict=True):
        per = [s.double() * torch.exp(-decay_exponent(replace(maps, diffusion=t), bi, bi * np.outer(gi, gi)))
               for s, t in zip(shares, tensors, strict=True)]  # fmt: skip
        series.append(sum(per))
    fit = kurtosis(torch.stack(series), b, g)
    torch.testing.assert_close(fit["md"].float(), truth.md, rtol=1e-3, atol=0)
    torch.testing.assert_close(fit["fa"].float(), truth.fa, rtol=0, atol=2e-3)
    torch.testing.assert_close(fit["mk"].float(), truth.mk, rtol=0.05, atol=0)
    if populations == 1:
        aligned = (fit["direction"].float() * truth.directions[0]).sum(0).abs()
        assert float(aligned.min()) > 0.9999


def test_the_kurtosis_of_grey_matter_is_the_one_asked_for():
    maps = uniform("cortical_grey")
    truth = fb.fibre_truth(
        maps, fb.Microstructure("synthetic", seed=1, kurtosis={"cortical_grey": 0.9})
    )
    torch.testing.assert_close(truth.mk, torch.full_like(truth.mk, 0.9), rtol=1e-3, atol=0)
    assert float(truth.fa.max()) < 1e-3 and not bool(truth.fractions.any())


def test_the_anatomical_layout_has_the_large_systems():
    maps = brain(matrix=128)
    # Above the ventricles, at the midline, the callosal fibres cross.
    above = render_volume(
        pt.PatientSpec("brain", "healthy", 3), matrix=128, fov_mm=224, field_t=3.0,
        slices=1, slice_mm=5.0, offset=6,
    )[0]  # fmt: skip
    d, s = anatomical_layout(above)
    ny, nx = above.pd.shape
    middle = (slice(ny // 2 - 4, ny // 2 + 4), slice(nx // 2 - 2, nx // 2 + 2))
    assert float(d[0, 0][middle].abs().min()) > 0.9
    assert bool((s[0][middle] > s[1:][(slice(None), *middle)].amax(0)).all())
    norm = d.norm(dim=1)
    torch.testing.assert_close(norm, torch.ones_like(norm), atol=1e-4, rtol=0)
    # The deep nuclei hold projection fibres alone, along the body.
    stem = tissue_mask(maps, "deep_grey")
    d, s = anatomical_layout(maps)
    assert float(s[1][stem].min()) == 1.0


def test_fibres_run_along_the_wall_of_a_ventricle():
    maps = brain(matrix=128)
    d, _ = anatomical_layout(maps)
    inside = tissue_mask(maps, "ventricle").float()
    gy, gx = torch.gradient(torch.nn.functional.avg_pool2d(inside[None, None], 9, 1, 4)[0, 0])
    size = (gx**2 + gy**2).sqrt()
    wall = (size > 0.8 * size.max()) & tissue_mask(maps, "white_matter")
    through = (d[:, 0] * gx + d[:, 1] * gy).abs() / size.clamp_min(1e-9)
    assert bool(wall.any()) and float(through[:, wall].mean()) < 0.25


def _walk(dimensions, radius, d, timing, moment, steps=1500, walkers=30000):
    """The signal of a random walk in a disc or ball: steps that leave it are not taken."""
    rng = np.random.default_rng(5)
    x = rng.uniform(-radius, radius, (4 * walkers, dimensions))
    x = x[(x**2).sum(1) < radius**2][:walkers]
    delta, big = timing
    dt = (big + delta) / steps
    sigma, phase = math.sqrt(2 * d * dt), np.zeros(len(x))
    for i in range(steps):
        t = (i + 0.5) * dt
        phase += ((t < delta) - float(t >= big)) * x[:, 0] * dt / delta * moment
        new = x + sigma * rng.normal(size=x.shape)
        x = np.where(((new**2).sum(1) < radius**2)[:, None], new, x)
    return float(np.cos(phase).mean())


@pytest.mark.parametrize(("dimensions", "of"), [(2, "cylinder"), (3, "sphere")])
def test_restriction_is_that_of_a_random_walk(dimensions, of):
    radius, d, timing = 4.0, 2.0, (8.0, 20.0)  # um, um^2/ms, ms
    q = 0.35  # rad/um: a decay of about a third, still Gaussian in phase
    apparent = getattr(rd, f"{of}_diffusivity")(radius, d * 1e-3, timing) * 1e3
    want = math.exp(-(q**2) * (timing[1] - timing[0] / 3) * apparent)
    assert 0.5 < want < 0.9
    assert _walk(dimensions, radius, d, timing, q) == pytest.approx(want, abs=0.015)


def test_restriction_has_its_closed_limits():
    # Short pulses, long time: R^2 / 4 Delta and R^2 / 5 Delta; no walls: free water.
    assert rd.cylinder_diffusivity(3, 2e-3, (1e-4, 1e5)) == pytest.approx(9e-6 / 400, rel=1e-3)
    assert rd.sphere_diffusivity(3, 2e-3, (1e-4, 1e5)) == pytest.approx(9e-6 / 500, rel=1e-3)
    assert rd.cylinder_diffusivity(2000, 2e-3, (5, 20)) == pytest.approx(2e-3, rel=0.01)
    assert rd.sphere_diffusivity(2000, 2e-3, (5, 20)) == pytest.approx(2e-3, rel=0.01)
    with pytest.raises(ValueError, match="timing is"):
        rd.sphere_diffusivity(3, 2e-3, (20, 5))


def test_cells_and_axons_restrict_and_keep_the_mean_diffusivity():
    maps = uniform("tumour_rim")
    cells = {"tumour_rim": (0.4, 6.0)}
    micro = fb.Microstructure("synthetic", seed=1, cells=cells, timing=(15.0, 40.0))
    truth = fb.fibre_truth(maps, micro)
    held = rd.sphere_diffusivity(6.0, fb.INSIDE, (15.0, 40.0))
    rest = (0.8e-3 - 0.4 * held) / 0.6
    want = 3 * (0.4 * held**2 + 0.6 * rest**2 - 0.8e-3**2) / 0.8e-3**2
    assert float(truth.mk[0, 0]) == pytest.approx(want, rel=1e-3)
    assert float(truth.md[0, 0]) == pytest.approx(0.8e-3, rel=1e-5)
    white = uniform("white_matter")
    thick = fb.Microstructure("synthetic", seed=1, axon_radius_um=4.0, timing=(15.0, 40.0))
    thin = fb.Microstructure("synthetic", seed=1)
    a, b = fb.fibre_truth(white, thick), fb.fibre_truth(white, thin)
    torch.testing.assert_close(a.md, b.md)
    assert bool((a.mk < b.mk).all())


def test_the_apparent_map_gives_the_signal_at_its_b_tensor_and_plays():
    maps = brain(matrix=16)
    seq = sequence(b_value=1000.0)
    b_tensor = scan(seq, maps, UNIT, noise_seed=None).b_tensor
    pools = scan(seq, fb.fibre_pools(maps), UNIT, noise_seed=None).kspace
    apparent = fb.fibre_adc(maps, b_tensor)
    got = scan(seq, apparent, UNIT, noise_seed=None).kspace
    torch.testing.assert_close(got, pools, rtol=0, atol=2e-3 * float(pools.abs().max()))
    assert apparent.record["fibre_adc"]["values"] == "assumption"


def test_refusals_name_the_way_out():
    maps = brain(matrix=8)
    seq = sequence()
    pools = fb.fibre_pools(maps)
    with pytest.raises(ValueError, match="fibre_adc"):
        play(seq, pools.layers[0], UNIT, matrix=(8, 8), noise_seed=None)
    with pytest.raises(ValueError, match="fibre_adc"):
        stack(pools.layers[0], "blurring")
    with pytest.raises(ValueError, match="pools of one slice"):
        stack(pools, "blurring")
    with pytest.raises(ValueError, match="layout must be one of"):
        fb.Microstructure("tracts")
    with pytest.raises(ValueError, match="needs timing"):
        fb.Microstructure(axon_radius_um=3.0)
    with pytest.raises(ValueError, match="need a seed"):
        fb.fibre_pools(maps, fb.Microstructure("synthetic"))
    with pytest.raises(ValueError, match="cells are for other tissues"):
        fb.Microstructure(cells={"white_matter": (0.5, 5.0)}, timing=(10.0, 30.0))
    with pytest.raises(ValueError, match="no tissue"):
        fb.fibre_pools(maps, fb.Microstructure(axon_share={"white": 0.5}))
    knee = render(pt.PatientSpec("knee", "healthy", 1, knee_adc=True), matrix=16)
    with pytest.raises(ValueError, match="layout='synthetic'"):
        fb.fibre_pools(knee)
    bad = replace(maps, diffusion=torch.zeros(3, *maps.pd.shape))
    with pytest.raises(ValueError, match="must be a float32 tensor"):
        scan(seq, bad, UNIT, noise_seed=None)


def test_a_seed_gives_the_same_fibres_and_another_seed_others():
    maps = brain(matrix=16)

    def first(seed):
        return fb.fibre_truth(maps, fb.Microstructure("synthetic", seed=seed)).directions

    assert torch.equal(first(5), first(5)) and not torch.equal(first(5), first(6))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("method", ["direct", "separable"])
def test_cuda_scans_the_pools_the_cpu_scans(method):
    from spectramr_io import _native

    if not hasattr(_native, "gpu_scanner_signal"):
        pytest.skip("spectramr_io was built without --features cuda")
    seq = sequence(b_value=1500.0)
    out = []
    for device in ("cpu", "cuda"):
        pools = fb.fibre_pools(brain(matrix=8, device=device))
        got = scan(seq, pools, UNIT, noise_seed=2, method=method).kspace
        assert got.device.type == device
        out.append(got.cpu())
    torch.testing.assert_close(out[1], out[0], rtol=0, atol=2e-5 * float(out[0].abs().max()))
