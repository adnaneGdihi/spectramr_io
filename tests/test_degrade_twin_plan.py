"""One planned twin call (``degrade/twin_plan.rs``) against the live Python twin.

The plan is read off a built ``DigitalTwinSimulator`` (``twin_plan``): each enabled stage at its own
effective severity (``_get_effective_cf``: progressive degradations, ranges, schedules) and the
scanner profile's levels. Every torch RNG call of the twin is recorded and injected, as in
``test_degrade_twin.py``. Bound: the stages' op bounds plus one ``FFT_RTOL`` for the twin's k-space
FFT pair that the plan does not share (each Rust stage keeps its own pair).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from spectramr.data.plane.project.digital_twin_plan import twin_plan
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
from spectramr.infrastructure.physics.digital_twin.simulator import (
    DigitalTwinSimulator,
)
from spectramr.infrastructure.physics.scanner_presets import M4RAW_03T, PRESETS
from spectramr.infrastructure.physics.scanner_profile import Sequence
from test_degrade_twin import (
    FFT_RTOL,
    MASTER,
    OP_BOUND,
    SHAPE,
    draws_of,
    make_x,
    recording,
    relmax,
)

B, C, H, W = SHAPE
CHAIN = (
    "motion", "b1", "b0", "eddy_current", "spike_noise", "rf_zipper", "noise", "undersampling",
    "rf_crosstalk",
)  # fmt: skip
CHAIN_DRAWS = [
    ("motion.rand", B * (2 * H + min(8, H))), ("b1.rand", 4 * B), ("b0.randn", 6 * B),
    ("eddy_current.randn", 2 * B), ("spike_noise.rand", B * (H * W + 2 * C * H * W)),
    ("rf_zipper.rows", None),
]  # fmt: skip


def make_twin(chain, **kw):
    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain if s in _NATIVE_STAGE_FLAGS})
    return DigitalTwinSimulator(
        im_size=(H, W), marker_type="none", mask_axis="phase", phase_encode_axis=-2, **flags, **kw
    )


def run_both(twin, counts, undersampled, cf):
    x = make_x()
    with recording() as log:
        want = twin(x, corruption_factor=cf, degradation_only=True, seed=99)[0].numpy()
    draws = draws_of(log, B, counts, undersampled)
    stages, levels = twin_plan(twin, cf=cf)
    got = np.empty_like(x.numpy())
    native.degrade_twin_into(x.numpy(), got, stages, levels, MASTER, draws=draws)
    bound = sum(OP_BOUND.get(s, 1) for s, _ in stages) + 1
    return got, want, stages, bound


@pytest.mark.parametrize("cf", [1.0, 0.4])
def test_each_stage_runs_at_its_own_effective_severity(cf):
    twin = make_twin(
        CHAIN,
        progressive_degradations=["motion", "b0", "noise", "undersampling"],
        degradation_ranges={"motion": (0.2, 0.8), "b0": (0.0, 0.5), "noise": (0.1, 0.9)},
    )
    got, want, stages, bound = run_both(twin, CHAIN_DRAWS, True, cf)
    thetas = dict(stages)
    assert thetas["motion"] == pytest.approx(0.2 + 0.6 * cf)
    assert thetas["b1"] == 1.0 and thetas["undersampling"] == pytest.approx(cf)
    assert len(set(thetas.values())) > 3
    assert relmax(got, want) <= bound * FFT_RTOL


def test_a_schedule_shapes_the_ramp_of_its_axis():
    twin = make_twin(
        CHAIN,
        progressive_degradations=list(CHAIN),
        degradation_schedules={"b1": "power_law", "eddy_current": "step"},
        degradation_schedule_power=3.0,
    )
    got, want, stages, bound = run_both(twin, CHAIN_DRAWS, True, 0.6)
    assert dict(stages)["b1"] == pytest.approx(0.6**3)
    assert dict(stages)["eddy_current"] == 1.0
    assert relmax(got, want) <= bound * FFT_RTOL


PROFILE_CHAIN = ("b0_distortion", "b1", "b0", "chemical_shift", "eddy_current", "noise")
PROFILE_DRAWS = [
    ("b0_distortion.randn", 10 * B), ("b1.rand", 4 * B), ("b0.randn", 6 * B),
    ("eddy_current.randn", None),
]  # fmt: skip


@pytest.mark.parametrize("name", ["m4raw_0.3T", "fastmri_3T", "epi_1.5T"])
def test_scanner_profile_levels_match_the_twin(name):
    profile = PRESETS.get(name) or replace(
        M4RAW_03T, name=name, b0_T=1.5, sequence=Sequence.EPI, fat_fraction=0.3
    )
    twin = make_twin(PROFILE_CHAIN, scanner_profile=profile)
    got, want, _, bound = run_both(twin, PROFILE_DRAWS, False, 1.0)
    _, levels = twin_plan(twin)
    assert levels["b0_field_scale"] == pytest.approx(profile.b0_T / 3.0)
    assert 1.0 / (levels["readout_bw_hz_per_px"] * W) == pytest.approx(twin.readout_dwell_s)
    assert levels["b0_shift_sequence"] in ("epi", "spin_warp")
    assert relmax(got, want) <= bound * FFT_RTOL


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"enable_motion": True, "motion_type": "periodic"}, "motion_type='periodic'"),
        ({"enable_motion": True, "motion_composite": ["rigid", "periodic"]}, "motion_composite"),
        ({"progressive_degradations": ["noise", "recon_apodization"]}, "registry axes"),
        ({"noise_covariance": "committed_m4raw"}, "noise_covariance"),
        ({"enable_undersampling": True, "mask_axis": "readout"}, "mask_axis resolving"),
        ({"enable_magic_angle": True, "marker_type": "cross"}, "marker_type='cross'"),
    ],
)
def test_options_the_plane_does_not_run_are_refused_by_name(kwargs, match):
    base = {"im_size": (H, W), "mask_axis": "phase", "phase_encode_axis": -2, "marker_type": "none"}
    twin = DigitalTwinSimulator(**{**base, **kwargs})
    with pytest.raises(ValueError, match=match):
        twin_plan(twin)


def test_markers_are_refused_by_name():
    with pytest.raises(ValueError, match="degradation_only=False"):
        twin_plan(make_twin(CHAIN), degradation_only=False)


@pytest.mark.parametrize(
    "stages, levels, err, match",
    [
        ([("b1", 1.0)], {}, ValueError, "receiver noise"),
        ([("noise", 1.0), ("b1", 1.0)], {}, ValueError, "twin's order"),
        ([("bogus", 1.0), ("noise", 1.0)], {}, ValueError, "no stage .bogus."),
        ([("noise", 1.0)], {"bogus": 1.0}, TypeError, "rejects level .bogus."),
        ([("noise", 1.0), ("undersampling", 1.0)], {"acceleration": 40.0}, ValueError,
         "not realisable"),
    ],
)  # fmt: skip
def test_a_bad_plan_raises_by_name(stages, levels, err, match):
    x = make_x().numpy()
    with pytest.raises(err, match=match):
        native.degrade_twin_into(x, np.empty_like(x), stages, levels, MASTER)


def test_a_native_draw_outside_a_scope_raises():
    x = make_x().numpy()
    with pytest.raises(ValueError, match="outside a draw scope"):
        native.degrade_twin_into(x, np.empty_like(x), [("noise", 1.0)], {}, None)


SIDE_CHAIN = ("b0_distortion", "b1", "noise", "undersampling")
SIDE_DRAWS = [("b0_distortion.randn", 10 * B), ("b1.rand", 4 * B)]


@pytest.mark.parametrize("sequence", [Sequence.EPI, Sequence.SPIN_ECHO])
def test_side_outputs_are_the_twins_last_fields(sequence):
    profile = replace(M4RAW_03T, name="side", sequence=sequence)
    twin = make_twin(SIDE_CHAIN, scanner_profile=profile)
    x = make_x()
    with recording() as log:
        twin(x, corruption_factor=1.0, degradation_only=True, seed=99)
    draws = draws_of(log, B, SIDE_DRAWS, True)
    stages, levels = twin_plan(twin, cf=1.0)
    got = np.empty_like(x.numpy())
    side = native.degrade_twin_into(
        x.numpy(), got, stages, levels, MASTER, draws=draws, side_outputs=True
    )
    assert side["last_elastic_displacement_px"] is None
    # the field's mean is summed in float64 here, in torch's float32 cascade there
    for key in ("last_b0_field", "last_pe_shift_field"):
        want = getattr(twin, key).numpy()
        assert np.abs(side[key] - want).max() <= 1e-5 * max(np.abs(want).max(), 1.0), key
    assert np.array_equal(side["last_undersampling_mask"], twin.last_undersampling_mask.numpy())
    assert side["last_b0_field"].shape == (B, H, W)
    assert side["last_undersampling_mask"].shape == (1, 1, H, 1)


def test_a_stage_that_did_not_fire_leaves_its_output_none():
    twin = make_twin(("b1", "noise"))
    x = make_x()
    stages, levels = twin_plan(twin, cf=1.0)
    side = native.degrade_twin_into(
        x.numpy(), np.empty_like(x.numpy()), stages, levels, MASTER, side_outputs=True
    )
    assert set(side) == {
        "last_b0_field", "last_pe_shift_field", "last_undersampling_mask",
        "last_elastic_displacement_px",
    }  # fmt: skip
    assert all(v is None for v in side.values())
    assert native.degrade_twin_into(x.numpy(), np.empty_like(x.numpy()), stages, levels, MASTER) is None
