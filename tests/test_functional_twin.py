"""The functional twin: activation recovered by a GLM, BOLD as TE times the fall of R2*, the series
from basis plays against the full simulation, and the options that must change nothing. SIMULATED."""

import dataclasses
import itertools
import math

import numpy as np
import pytest
import torch
from spectramr_io import patient_twin as pt
from spectramr_io.functional_nuisance import HeadMotion, Nuisance, draw_poses
from spectramr_io.functional_paradigm import HRF, Events, Rest, blocks, hrf_kernel, task_response
from spectramr_io.functional_regions import FunctionalSpec, draw_regions
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.functional_tissue import t2_prime_map
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.tissue_ops import tissue_mask

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 32
SCANNER = ScannerCondition(3.0, n_coils=2, coil_seed=1)
ALWAYS = Events((-60.0,), (600.0,))


def head(device="cpu", slices=1, pathology="healthy", seed=3):
    spec = pt.PatientSpec("brain", pathology, seed)
    return render_volume(
        spec, matrix=N, fov_mm=224, slices=slices, slice_mm=5.0, field_t=3.0, device=device
    )


def protocol(volumes, **kw):
    return FunctionalProtocol(
        volumes, matrix=(N, N), dwell_us=8.0, **{"tr_s": 2.0, "te_ms": 30.0, **kw}
    )


def patch(maps, slices=1):
    """One square region of 8 x 8 voxels, left of the centre, in every slice named."""
    h, w = maps[0].pd.shape
    out = torch.zeros((1, len(maps), h, w), dtype=torch.bool, device=maps[0].pd.device)
    out[0, :slices, h // 2 - 8 : h // 2 + 8, w // 4 : w // 4 + 16] = True
    return out


def run(maps, volumes, spec, *, scanner=SCANNER, **kw):
    proto = kw.pop("proto", None) or protocol(volumes)
    return functional_series(maps, scanner, proto, spec, **{"noise_seed": None, **kw})


def same(a, b):
    return torch.equal(torch.view_as_real(a.kspace), torch.view_as_real(b.kspace))


def test_no_activation_gives_a_constant_series():
    maps = head()
    out = run(maps, 4, FunctionalSpec(blocks(on_s=4, off_s=2, count=2), 1, amplitude_per_s=0.0))
    assert out.kspace.shape == (4, 1, 2, N, N) and out.kspace.abs().amax() > 0
    assert all(torch.equal(out.kspace[0], out.kspace[v]) for v in range(4))


def test_the_volume_is_the_play_of_the_scanner():
    maps = head()
    proto = protocol(1)
    out = run(maps, 1, FunctionalSpec(ALWAYS, 1, regions=0), proto=proto, method="cells")
    direct = play(
        proto.sequence(5.0), maps[0], SCANNER, matrix=(N, N), noise_seed=None,
        t2_prime_ms=t2_prime_map(maps[0], table="published"),
    )  # fmt: skip
    assert torch.equal(
        out.kspace.abs().flatten().sort().values, direct.signal.abs().flatten().sort().values
    )


def test_the_basis_agrees_with_the_full_simulation_within_its_bound():
    maps = head()
    # Only tissue whose R2' exceeds the fall: the full simulation wants a positive T2' everywhere.
    mask = patch(maps) & tissue_mask(maps[0], "cortical_grey", "white_matter")
    proto = protocol(1)
    spec = FunctionalSpec(ALWAYS, 1, amplitude_per_s=2.5, hrf=HRF(spread=0.0), masks=mask)
    fast = run(maps, 1, spec, proto=proto, method="cells")
    rest = run(maps, 1, dataclasses.replace(spec, amplitude_per_s=0.0), proto=proto, method="cells")
    fall = float(fast.courses[0, 0, 0])
    assert abs(fall - 2.5) < 1e-3
    rate = 1000.0 / t2_prime_map(maps[0], table="published") - fall * mask[0, 0]
    full = play(
        proto.sequence(5.0), maps[0], SCANNER, matrix=(N, N), noise_seed=None,
        t2_prime_ms=(1000.0 / rate).float(),
    ).signal  # fmt: skip
    at = fast.kspace[0, 0].flatten(1)
    seq = proto.sequence(5.0).timeline()
    k = np.concatenate([e.k for e in seq])
    place = (np.rint(k[:, 1] * 0.224) + N // 2) * N + np.rint(k[:, 0] * 0.224) + N // 2
    full_grid = torch.zeros_like(at)
    full_grid[:, torch.from_numpy(place.astype(np.int64))] = full
    off = (at - full_grid).abs().amax()
    effect = (at - rest.kspace[0, 0].flatten(1)).abs().amax()
    bound = fast.record["taylor_bound"]
    assert 0 < bound < 1e-2
    assert off <= bound * full.abs().amax() + 1e-6 * full.abs().amax()
    assert off < 0.02 * effect


def test_bold_is_the_echo_time_times_the_fall_of_r2():
    """Everywhere active: the sample at the centre of k-space, read at TE, grows by TE dR2*."""
    maps = head()
    every = torch.ones((1, 1, *maps[0].pd.shape), dtype=torch.bool)
    spec = FunctionalSpec(ALWAYS, 1, amplitude_per_s=0.8, hrf=HRF(spread=0.0), masks=every)
    on = run(maps, 1, spec)
    off = run(maps, 1, dataclasses.replace(spec, amplitude_per_s=0.0))
    centre = (0, 0, slice(None), N // 2, N // 2)
    change = (on.kspace[centre].abs() / off.kspace[centre].abs() - 1).numpy()
    np.testing.assert_allclose(change, 0.03 * 0.8, rtol=0.02)


def test_a_glm_recovers_the_amplitude_and_the_mask():
    maps = head()
    mask = patch(maps)
    design = blocks(on_s=10, off_s=10, count=3)
    spec = FunctionalSpec(design, 1, amplitude_per_s=1.0, hrf=HRF(spread=0.0), masks=mask)
    out = run(maps, 30, spec)
    y = out.magnitude()[:, 0].flatten(1).double()
    x = torch.stack([torch.ones(30), out.design[:, 0, 0]], 1).double()
    beta = torch.linalg.lstsq(x, y).solution.reshape(2, N, N)
    tissue = beta[0] > 0.2 * beta[0].amax()
    fall = torch.where(tissue, beta[1] / beta[0].clamp_min(1e-12) / 0.03, 0.0)
    inside = (out.region_fraction[0, 0] == 1) & tissue
    core = inside.clone()
    for shift, dim in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        core &= torch.roll(inside, shift, dim)
    far = tissue & (torch.nn.functional.max_pool2d(out.activation.float(), 5, 1, 2)[0] == 0)
    assert int(core.sum()) >= 16
    assert abs(float(fall[core].median()) - 1.0) < 0.15
    assert float(fall[far].abs().median()) < 0.05
    found = fall > 0.5
    truth = out.activation[0] & tissue
    dice = 2 * (found & truth).sum() / (found.sum() + truth.sum())
    assert float(dice) > 0.8


def test_each_slice_sees_the_brain_at_its_own_time():
    maps = head(slices=2)
    design = blocks(on_s=6, off_s=4, count=2)
    spec = FunctionalSpec(design, 1, hrf=HRF(spread=0.0), masks=patch(maps, slices=2))
    out = run(maps, 8, spec)
    np.testing.assert_allclose(out.slice_times_s[:, 1] - out.slice_times_s[:, 0], 1.0)
    for s in range(2):
        want = 0.8 * task_response(design, hrf_kernel(HRF()), out.slice_times_s[:, s] + 0.03)
        np.testing.assert_allclose(out.courses[:, s, 0].numpy(), want, rtol=1e-6, atol=1e-7)
    assert not torch.allclose(out.courses[:, 0], out.courses[:, 1])


def test_the_same_seeds_give_the_same_series_and_options_off_change_nothing():
    maps = head()
    spec = FunctionalSpec(Rest(), 5, radius_mm=15)
    a = run(maps, 3, spec, noise_seed=7)
    assert same(a, run(maps, 3, spec, noise_seed=7))
    assert not same(a, run(maps, 3, spec, noise_seed=8))
    clean = run(maps, 3, spec)
    still = Nuisance(motion=HeadMotion(walk_mm=0, walk_deg=0, jerk_mm=0, jerk_deg=0))
    assert same(clean, run(maps, 3, spec, nuisance=Nuisance()))
    assert same(clean, run(maps, 3, spec, nuisance=still))
    kinds = [clean, *(run(maps, 3, spec, r2_prime=v) for v in ("assumed", False))]
    assert not any(same(a, b) for a, b in itertools.combinations(kinds, 2))
    with pytest.raises(ValueError, match="'published'"):
        run(maps, 3, spec, r2_prime=True)
    assert clean.design.shape == (3, 1, 2) and clean.courses.shape == (3, 1, 4)


def test_nuisances_disturb_and_the_field_shift_has_the_sign_of_the_play():
    maps = head()
    proto = protocol(3)
    spec = FunctionalSpec(ALWAYS, 1, regions=0)
    out = run(maps, 3, spec, proto=proto, nuisance=Nuisance(drift_hz=300.0), method="cells")
    shift = float(out.b0_shift_hz[2, 0])
    assert abs(shift) > 100
    direct = run(
        maps, 1, spec, proto=protocol(1), method="cells",
        scanner=dataclasses.replace(SCANNER, b0_hz=shift),
    )  # fmt: skip
    assert (out.kspace[2] - direct.kspace[0]).abs().amax() < 0.02 * direct.kspace.abs().amax()
    errors = ScannerErrors(gradient_delay_us=(2.0, 0.0, 0.0))
    ghost = run(maps, 1, spec, scanner=dataclasses.replace(SCANNER, errors=errors))
    assert not same(ghost, run(maps, 1, spec))
    full = run(maps, 3, FunctionalSpec(Rest(), 2), nuisance=Nuisance.typical(1), noise_seed=1)
    assert torch.isfinite(full.kspace.abs()).all()


def test_head_motion_moves_later_volumes():
    motion = HeadMotion(walk_mm=1.0, walk_deg=1.0, jerk_rate=0.0)
    poses = draw_poses(motion, 3, 0)
    assert not poses[0].any() and poses[1:].any()
    maps = head()
    spec = FunctionalSpec(ALWAYS, 1, regions=0)
    out = run(maps, 3, spec, nuisance=Nuisance(motion=motion))
    still = run(maps, 3, spec)
    away = (out.kspace - still.kspace).abs().amax((1, 2, 3, 4)) / still.kspace.abs().amax()
    assert away[0] < 5e-5 < 0.01 < away[2]
    np.testing.assert_array_equal(out.motion, poses)


def field(maps):
    """A static off-resonance as above the sinuses, Hz."""
    h, w = maps[0].pd.shape
    y = torch.linspace(-1, 1, h, device=maps[0].pd.device)[:, None]
    x = torch.linspace(-1, 1, w, device=maps[0].pd.device)
    return 50 * torch.exp(-((y + 0.4) ** 2 + x**2) / 0.05) + 10 * x * y


@pytest.mark.parametrize("device", DEVICES)
def test_the_default_shares_the_plays(device):
    maps, spec = head(device), FunctionalSpec(ALWAYS, 1, radius_mm=15)
    default = run(maps, 2, spec)
    assert default.record["method"] == "shared"
    assert torch.equal(default.kspace, run(maps, 2, spec, method="shared").kspace)


@pytest.mark.parametrize("device", DEVICES)
def test_one_shared_play_agrees_with_the_cells_in_every_pose(device):
    """Against the engine that follows every cell, a play for each weight and pose."""
    maps = head(device, slices=2)
    spec = FunctionalSpec(blocks(on_s=4, off_s=2, count=2), 2, radius_mm=15)
    motion = HeadMotion(walk_mm=1.0, walk_deg=1.0, jerk_rate=0.0)
    nuisance = dataclasses.replace(Nuisance.typical(3), motion=motion)
    scanner = dataclasses.replace(
        SCANNER, b0_hz=field(maps), errors=ScannerErrors(gradient_delay_us=(1.0, 0.0, 0.0))
    )
    fast, full = (
        run(maps, 4, spec, scanner=scanner, nuisance=nuisance, noise_seed=3, method=m)
        for m in ("shared", "cells")
    )
    assert len(np.unique(fast.motion, axis=0)) == 4
    assert (fast.kspace - full.kspace).abs().amax() < 1e-4 * full.kspace.abs().amax()
    assert torch.equal(fast.activation, full.activation)


@pytest.mark.parametrize("device", DEVICES)
def test_the_weights_of_the_fit_may_be_interpolated_over_a_readout(device, monkeypatch):
    """Against the weights evaluated at every sample, with a field gradient and moving poses."""
    from spectramr_io import scanner_tissue_sum as tissue_sum

    monkeypatch.setattr(tissue_sum, "worth", lambda *_: False)
    maps = head(device)
    spec = FunctionalSpec(ALWAYS, 1, radius_mm=15)
    motion = HeadMotion(walk_mm=1.0, walk_deg=1.0, jerk_rate=0.0)
    scanner = dataclasses.replace(SCANNER, b0_hz=field(maps))
    seen, nodes = [], tissue_sum._interpolation
    monkeypatch.setattr(tissue_sum, "_interpolation", lambda t: seen.append(1) or nodes(t))
    kw = {"scanner": scanner, "nuisance": Nuisance(motion=motion, seed=3)}
    fast = run(maps, 4, spec, **kw).kspace
    assert seen
    seen.clear()
    monkeypatch.setattr(tissue_sum, "_NODES", 10**6)
    full = run(maps, 4, spec, **kw).kspace
    assert not seen
    assert 0 < (fast - full).abs().amax() < 3e-5 * full.abs().amax()


def test_a_field_that_turns_far_in_a_readout_is_not_interpolated(monkeypatch):
    from spectramr_io import scanner_tissue_sum as tissue_sum

    def refuse(_):
        raise AssertionError("interpolated")

    monkeypatch.setattr(tissue_sum, "worth", lambda *_: False)
    monkeypatch.setattr(tissue_sum, "_interpolation", refuse)
    maps, spec = head("cpu"), FunctionalSpec(ALWAYS, 1, radius_mm=15)
    with pytest.raises(AssertionError, match="interpolated"):
        run(maps, 1, spec, scanner=dataclasses.replace(SCANNER, b0_hz=field(maps)))
    # The field reaches 60 Hz and a readout lasts about 0.25 ms: 0.05 rad to either side.
    monkeypatch.setattr(tissue_sum, "_SMOOTH_RAD", 0.02)
    run(maps, 1, spec, scanner=dataclasses.replace(SCANNER, b0_hz=field(maps)))


def test_the_interpolation_is_exact_for_polynomials():
    from spectramr_io.scanner_tissue_sum import _NODES, _SMOOTH_RAD, _interpolation

    t = np.linspace(0.02, 0.05, 2048)[None] + np.array([[0.0], [0.1]])
    nodes, matrix = _interpolation(t)
    x = np.linspace(-1, 1, 2048)
    assert len(nodes) == _NODES and nodes[_NODES // 2] == 1024
    for power in (0, 1, 5, _NODES - 1):
        np.testing.assert_allclose(matrix @ x[nodes] ** power, x**power, atol=1e-11)
    wave = np.exp(1j * _SMOOTH_RAD * x)
    assert abs(matrix @ wave[nodes] - wave).max() < 2e-7


def test_the_copies_of_a_sequence_start_from_equilibrium():
    from spectramr_io.functional_play import APART_S, copies

    text = protocol(1).text(5.0)
    one, three = protocol(1).sequence(5.0).timeline(), copies(text, 3).timeline()
    assert len(three) == 3 * len(one) and math.exp(-APART_S / 4.3) < 1e-6
    for i, event in enumerate(three):
        like = one[i % len(one)]
        np.testing.assert_allclose(event.k, like.k, atol=1e-6)
        np.testing.assert_allclose(
            event.sample_times_s - event.t_excitation_s,
            like.sample_times_s - like.t_excitation_s, atol=1e-9,
        )  # fmt: skip


def test_regions_are_grey_matter_outside_the_lesion():
    maps = head(slices=3, pathology="stroke")
    spec = FunctionalSpec(ALWAYS, 4, regions=4)
    masks = draw_regions(maps, spec)
    assert torch.equal(masks, draw_regions(maps, spec))
    assert int(masks.sum(0).amax()) == 1 and all(bool(m.any()) for m in masks)
    lesion = torch.stack([m.lesion for m in maps]) > 0
    grey = torch.stack([tissue_mask(m, "cortical_grey") for m in maps])
    assert lesion.any() and not (masks & lesion).any() and not (masks & ~grey).any()
    everywhere = torch.ones_like(masks[:1])
    given = draw_regions(maps, dataclasses.replace(spec, regions=None, masks=everywhere))
    assert not (given & lesion).any()


def test_a_gradient_echo_takes_one_line_per_repetition():
    maps = head()
    proto = protocol(2, family="gradient_echo", tr_s=None, line_tr_ms=40.0, te_ms=20.0)
    out = run(maps, 2, FunctionalSpec(blocks(on_s=1, off_s=1, count=2), 1), proto=proto)
    assert math.isclose(out.record["volume_s"], N * 0.04)
    assert out.kspace.shape == (2, 1, 2, N, N) and out.kspace.abs().amax() > 0


def test_a_protocol_that_cannot_hold_the_slices_or_the_maps_is_refused():
    maps = head()
    spec = FunctionalSpec(ALWAYS, 1, regions=0)
    with pytest.raises(ValueError, match="too short"):
        run(maps, 1, spec, proto=protocol(1, tr_s=0.02))
    with pytest.raises(ValueError, match="matrix"):
        run(maps, 1, spec, proto=FunctionalProtocol(1, matrix=(16, 16), tr_s=2.0))


@pytest.mark.parametrize(
    "make",
    [
        lambda: protocol(1, family="spin_echo"),
        lambda: protocol(1, tr_s=None),
        lambda: protocol(1, slice_order="random"),
        lambda: Nuisance(drift_percent=-1.0),
        lambda: HeadMotion(jerk_rate=2.0),
        lambda: FunctionalSpec("block", 1),
        lambda: FunctionalSpec(Rest(), 1, regions=2),
        lambda: FunctionalSpec(ALWAYS, 1, regions=2, masks=torch.zeros((1, 1, 2, 2))),
    ],
)
def test_unknown_and_conflicting_options_are_refused(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.skipif(len(DEVICES) == 1, reason="needs CUDA")
def test_cpu_and_cuda_agree():
    spec = FunctionalSpec(blocks(on_s=4, off_s=2, count=2), 2, radius_mm=15)
    motion = HeadMotion(walk_mm=0.5, jerk_rate=0.0)
    nuisance = dataclasses.replace(Nuisance.typical(3), motion=motion)
    a, b = (run(head(d, slices=2), 4, spec, nuisance=nuisance, noise_seed=3) for d in DEVICES)
    assert torch.equal(a.activation, b.activation.cpu())
    assert (a.kspace - b.kspace.cpu()).abs().amax() < 1e-3 * a.kspace.abs().amax()


def test_the_head_motion_is_not_a_draw_of_the_next_run():
    from spectramr_io.functional_nuisance import HeadMotion, draw_poses

    motion = HeadMotion(walk_mm=1.0, walk_deg=1.0, jerk_rate=0.0)
    poses = [draw_poses(motion, 64, seed) for seed in range(3)]
    assert np.array_equal(poses[0], draw_poses(motion, 64, 0))
    steps = [np.diff(p, axis=0) for p in poses]
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        walk = torch.randn((64, 3), generator=g, dtype=torch.float64).numpy()[1:]
        assert all(abs(np.corrcoef(s.ravel(), walk.ravel())[0, 1]) < 0.4 for s in steps)
    assert np.std(np.concatenate(steps)) == pytest.approx(1.0, rel=0.1)
