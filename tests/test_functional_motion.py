"""Head motion of a functional series: the random walk, and the head that returns against published sizes."""

import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("torch")

from spectramr_io import _native
from spectramr_io.functional_motion import GROUPS, HeadMotion, draw_poses

EXACT = {"step_mm": 0.0, "step_deg": 0.0}


def returns(**kw):
    return HeadMotion(kind="returns", **{"jerk_rate": 0.0, **EXACT, **kw})


def test_the_walk_keeps_its_bits():
    """Against the draws as they were before the second kind, written out."""
    import torch

    g = torch.Generator().manual_seed(_native.derive_seed(5, "head_motion", []))
    walk, jerk = (torch.randn((40, 3), generator=g, dtype=torch.float64).numpy() for _ in "ab")
    now = torch.rand(40, generator=g, dtype=torch.float64).numpy() < 0.02
    step = walk * [0.05, 0.05, 0.05]
    step += now[:, None] * jerk * [1.0, 1.0, 1.0]
    step[0] = 0.0
    want = np.rint(step.cumsum(0) / 0.1) * 0.1 + 0.0
    assert np.array_equal(draw_poses(HeadMotion(), 40, 5), want)
    assert np.array_equal(draw_poses(HeadMotion(), 40, 5, 2.0), want)


def test_a_head_that_returns_has_its_spread_step_and_memory():
    motion = returns(spread_mm=0.2, spread_deg=0.1, return_s=20.0)
    out = np.stack([draw_poses(motion, 400, seed, 2.0) for seed in range(300)])
    assert not out[:, 0].any()
    # Far from the first volume its own place and that of the first add up.
    late = out[:, 200:].std(axis=(0, 1))
    np.testing.assert_allclose(late, np.sqrt(2) * np.array([0.2, 0.2, 0.1]), rtol=0.07)
    steps = np.diff(out, axis=1).std(axis=(0, 1))
    want = math.sqrt(2 - 2 * math.exp(-2.0 / 20.0)) * np.array([0.2, 0.2, 0.1])
    np.testing.assert_allclose(steps, want, rtol=0.02)
    # It stays there: the walk with the same steps is three times as far away after 400 volumes.
    walk = HeadMotion(walk_mm=float(steps[0]), walk_deg=0.0, jerk_rate=0.0, **EXACT)
    far = np.stack([draw_poses(walk, 400, seed)[-1, 0] for seed in range(300)]).std()
    assert far > 3 * out[:, -1, 0].std()


def test_brief_jerks_pass_and_lasting_ones_last():
    brief = returns(brief_rate=0.03, brief_mm=2.0, brief_deg=1.0, brief_s=4.0)
    out = np.stack([draw_poses(brief, 300, seed, 2.0) for seed in range(200)])
    still = np.isclose(out - np.median(out, axis=1, keepdims=True), 0.0, atol=1e-9).all(-1)
    assert still.mean() == pytest.approx(0.97**2, abs=0.01)  # each lasts for two volumes
    lasting = returns(jerk_rate=0.03, jerk_mm=2.0, jerk_deg=1.0)
    steps = np.diff(np.stack([draw_poses(lasting, 300, s, 2.0) for s in range(200)]), axis=1)
    moved = steps.any(-1)
    assert moved.mean() == pytest.approx(0.03, abs=0.003)
    np.testing.assert_allclose(steps[moved].std(0), [2.0, 2.0, 1.0], rtol=0.05)


def rms(d):
    """The RMS displacement in a sphere of 80 mm of ``(..., 6)`` mm and degrees."""
    turned = np.radians(d[..., 3:])
    return np.sqrt((d[..., :3] ** 2).sum(-1) + 80.0**2 / 5 * 2 * (turned**2).sum(-1))


@pytest.mark.parametrize(
    ("group", "volumes", "tr"), [("adults", 300, 2.01), ("children", 255, 1.7)]
)
def test_published_sizes_give_the_measured_displacements(group, volumes, tr):
    """About six axes, two draws of three with the same jerks and patient, as the papers measure them.
    The children's paper leaves out runs of more than 1.5 mm from the reference and 0.55 mm a step."""
    sizes = GROUPS[group]["sizes"]
    rng = np.random.default_rng(1)
    place = np.empty((800, volumes, 6))
    motion = returns(
        spread_mm=sizes["spread"], spread_deg=sizes["spread"], return_s=sizes["return_s"]
    )
    for i in range(len(place)):
        a, b = (draw_poses(motion, volumes, 2 * i + k, tr) for k in (0, 1))
        place[i] = np.concatenate([a, b], 1)
    jerks = rng.random((800, volumes, 1)) < sizes.get("brief_rate", 0.0)
    place += jerks * rng.normal(size=place.shape) * sizes.get("brief", 0.0)
    sigma = math.sqrt(math.log1p(sizes["patient_spread"] ** 2))
    place *= np.exp(sigma * rng.normal(size=(800, 1, 1)) - sigma**2 / 2)
    away = rms(place - place[:, volumes // 2, None])
    steps = np.diff(place, axis=1)
    measured = GROUPS[group]["measured"]
    run = away.mean(1)
    run = run if group == "adults" else run[run < 1.5]
    assert run.mean() == pytest.approx(measured["from_reference_mm"][0], rel=0.1)
    assert run.std() == pytest.approx(measured["from_reference_mm"][1], rel=0.25)
    if group == "adults":
        assert rms(steps).mean() == pytest.approx(measured["step_mm"][0], rel=0.1)
    else:
        between = np.linalg.norm(steps[..., :3], axis=-1).mean(1)
        between = between[between < 0.55]
        assert between.mean() == pytest.approx(measured["step_mm"][0], rel=0.15)
        assert between.std() == pytest.approx(measured["step_mm"][1], rel=0.2)
        assert np.median(away.max(1)) == pytest.approx(measured["largest_mm"], rel=0.15)


def test_the_drawn_poses_carry_the_published_sizes():
    """What ``draw_poses`` does with them, jerks and patients among it, against the same made of parts."""
    motion = dataclasses.replace(HeadMotion.published("children"), **EXACT)
    out = np.stack([draw_poses(motion, 255, seed, 1.7) for seed in range(1500)])
    steps = np.diff(out, axis=1)[..., 0]
    drift = 0.5**2 * (2 - 2 * math.exp(-1.7 / 600.0))
    want = (drift + 2 * 0.05 * 1.1**2) * (1 + 0.6**2)  # a jerk makes two steps; E f^2 = 1 + cv^2
    assert steps.var() == pytest.approx(want, rel=0.1)
    per_patient = np.abs(steps).mean(1)
    assert per_patient.std() / per_patient.mean() == pytest.approx(0.6, abs=0.12)
    rounded = draw_poses(HeadMotion.published(), 100, 3, 2.0) / 0.05
    np.testing.assert_allclose(rounded, np.rint(rounded), atol=1e-9)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: HeadMotion(kind="drift"), "kind must be one of"),
        (lambda: HeadMotion(spread_mm=0.1), "spread_mm has no effect"),
        (lambda: HeadMotion(kind="returns", walk_mm=0.2), "walk_mm has no effect"),
        (lambda: HeadMotion(kind="returns", brief_rate=1.5), "brief_rate <= 1"),
        (lambda: HeadMotion(kind="returns", return_s=0.0), "return_s > 0"),
        (lambda: HeadMotion.published("old"), "group must be one of"),
        (lambda: draw_poses(HeadMotion.published(), 5, 1), "needs tr_s"),
    ],
)
def test_what_has_no_effect_or_no_meaning_is_refused(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_a_series_moves_as_its_poses_say():
    from spectramr_io import patient_twin as pt
    from spectramr_io.functional_nuisance import Nuisance
    from spectramr_io.functional_paradigm import Events
    from spectramr_io.functional_regions import FunctionalSpec
    from spectramr_io.functional_series import FunctionalProtocol, functional_series
    from spectramr_io.patient_volume import render_volume
    from spectramr_io.scanner_twin import ScannerCondition

    size = {"matrix": 32, "fov_mm": 224.0, "slices": 1, "slice_mm": 5.0, "field_t": 3.0}
    maps = render_volume(pt.PatientSpec("brain", "healthy", 3), **size, device="cpu")
    motion = HeadMotion.published("children")
    out = functional_series(
        maps, ScannerCondition(3.0, n_coils=2, coil_seed=1),
        FunctionalProtocol(6, matrix=(32, 32), tr_s=1.7, te_ms=35.0),
        FunctionalSpec(Events((0.0,), (1000.0,)), 1, radius_mm=15),
        nuisance=Nuisance(motion=motion, seed=4), noise_seed=None,
    )  # fmt: skip
    assert np.array_equal(np.asarray(out.motion), draw_poses(motion, 6, 4, 1.7))
    assert out.record["nuisance"]["motion"]["kind"] == "returns"
