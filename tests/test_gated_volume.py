"""A phase-contrast volume over real beats against sums made here, and against the ideally gated one."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gated_volume, gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.cine_order import retrospective_plan
from spectramr_io.flow_moments import echo_moments
from spectramr_io.heart_rhythm import END_SYSTOLE, Heartbeat, _beats
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast import encoding_files
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_read import read_periods
from spectramr_io.vessel_wall import Walls
from spectramr_io.volume_flow import instants

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, FOV, SLAB, FRAMES = 24, 4, 200.0, 48.0, 4
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
SCAN = {"matrix": (NZ, N, N), "slab_mm": SLAB, "venc_cm_s": 120.0, "tr_ms": 7.0, "te_ms": 4.0,
        "flip_deg": 12.0, "dwell_us": 10.0, "pulse_ms": 1.0, "noise_seed": None, "axes": ("z",)}  # fmt: skip
VIEWS = 4  # 24 beats for 96 lines
RHYTHM = Heartbeat(
    900.0, start=0.3137, beats_ms=(900.0, 560.0, 1250.0, 800.0) * 8,
    strengths=(1.0, 0.6, 1.0, 0.8) * 8, before=1,
)  # fmt: skip


def patient(device="cpu", **kw):
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=FOV, slices=NZ,
        slice_mm=SLAB / NZ, field_t=3.0, device=device,
    )  # fmt: skip
    layers = vv.paint_vessels(layers, {"p": vv.Path([[-12, -10, -40], [12, 15, 40]], 24.0)})
    speeds = {"p": vf.Vessel(80.0, 20.0, (0, 0, 1))}
    return layers, vv.vessel_flow(layers, frames=FRAMES, speeds=speeds, **kw)


def relative(got, want):
    return float((got - want).norm() / want.norm())


def by_hand(flow, h, encodings=2):
    """``(phase, encoding, line)`` speed on the axis and the readout ``(phase, line)``: one line after the other."""
    b, step = _beats(h), 7e-3
    frame, line, time, readout = retrospective_plan(NZ * N, FRAMES, encodings * step, VIEWS, h)
    speed, number = np.zeros((FRAMES, encodings, NZ * N)), np.zeros((FRAMES, NZ * N), int)
    for f, row, t, r in zip(frame, line, time, readout, strict=True):
        number[f, row] = r
        for e in range(encodings):
            at = t + e * step
            i = int(np.flatnonzero(b["waves"] <= at)[-1])
            late, systole = at - b["waves"][i], b["systole"][i]
            rest = (late - systole) / (b["rr"][i] - systole)
            share = (
                END_SYSTOLE * late / systole if rest < 0 else END_SYSTOLE + (1 - END_SYSTOLE) * rest
            )
            # The frame's own volume, over its own time.
            j = int(share * FRAMES)
            lo, hi = j / FRAMES, (j + 1) / FRAMES
            early, after = max(min(hi, END_SYSTOLE) - lo, 0), hi - max(lo, END_SYSTOLE)
            lasts = early / END_SYSTOLE * systole + max(after, 0) / (1 - END_SYSTOLE) * (
                b["rr"][i] - systole
            )
            volume = flow.waves_cm_s[0, j] * b["stroke"][i]
            usual = h.rr_ms * 1e-3
            grown = early * usual + max(after, 0) / (1 - END_SYSTOLE) * (b["rr"][i] - systole)
            speed[f, e, row] = volume * grown / lasts
    return speed, number


@pytest.mark.parametrize("device", DEVICES)
def test_every_line_has_the_speed_of_its_own_beat(device):
    """A plug along z without inflow turns the blood of each line by its speed there: against a sum per line."""
    layers, flow = patient(device, heartbeat=RHYTHM, profile="plug", inflow=False)
    flow = replace(
        flow, unit=torch.tensor([[0.0], [0.0], [1.0]], device=device).expand_as(flow.unit).clone()
    )
    scan = acquire_volume_phase_contrast(layers, SCANNER, flow=flow, views=VIEWS, **SCAN)
    still = replace(flow, waves_cm_s=0 * flow.waves_cm_s)
    own = torch.zeros(math.prod(flow.shape), dtype=torch.bool, device=device)
    own[flow.cells] = True
    own = own.unflatten(0, flow.shape)
    alone = [replace(m, pd=torch.where(o, m.pd, 0.0)) for m, o in zip(layers, own, strict=True)]
    rest, blood = (
        acquire_volume_phase_contrast(m, SCANNER, flow=still, views=VIEWS, **SCAN).kspace[0]
        for m in (layers, alone)
    )
    speed, number = by_hand(flow, RHYTHM)
    kw = {k: SCAN[k] for k in ("tr_ms", "te_ms", "flip_deg", "venc_cm_s")}
    files, *_ = encoding_files(
        ("z",), "compensated", {"dwell_us": 10.0, "pulse_ms": 1.0}, field_t=3.0,
        centre=NZ // 2 * N + N // 2, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=SLAB, partitions=NZ, **kw,
    )  # fmt: skip
    centre, worst, changed = N // 2, [], []
    for p in range(FRAMES):
        for e, seq in enumerate(files):
            mid = np.stack([np.asarray(r["q"])[len(r["q"]) // 2] for r in read_periods(seq, 3.0)[2]])
            m1 = (echo_moments(seq, 3.0)[0] - scan.record["velocity_at_s"] * mid)[:, 2]
            turn = torch.tensor(np.exp(-2j * math.pi * m1 * speed[p, e] * 1e-2), device=device)
            b, r = (v[e, ..., centre].flatten(1) for v in (blood, rest))
            want = b * (turn - 1)
            got = scan.kspace[p, e, ..., centre].flatten(1) - r
            worst.append(relative(got, want.to(got)))
            # The speed of a regular beat for every line would be wrong.
            usual = np.exp(-2j * math.pi * m1 * flow.waves_cm_s[0, p] * 1e-2)
            changed.append(relative(b * (torch.tensor(usual, device=device) - 1), want))
    print("change of each line", max(worst), "with the speed of a regular beat", max(changed))
    assert max(worst) < 2e-4 and max(changed) > 0.1
    # The truth of a phase is the mean over its readouts.
    axis = scan.velocity_cm_s[:, 0].flatten(1).amax(1).cpu().numpy()
    assert np.allclose(axis, speed.mean((1, 2)), rtol=1e-5)
    assert scan.record["phases"] == "retrospective" and scan.record["views"] == VIEWS
    assert scan.record["scan_s"] == pytest.approx((number.max() + 1) * 0.014)


@pytest.mark.parametrize("walls", [None, {"p": 0.1}])
def test_equal_beats_are_the_ideally_gated_scan(walls):
    """The phases last 225 ms and the readouts lie within 28 ms of their middle."""
    scans = []
    for h, views in (
        (Heartbeat(900.0), None),
        (Heartbeat(900.0), VIEWS),
        (Heartbeat(900.0, beats_ms=(900.0,) * 30), VIEWS),
    ):
        layers, flow = patient(heartbeat=h, walls=None if walls is None else Walls(walls))
        scans.append(acquire_volume_phase_contrast(layers, SCANNER, flow=flow, views=views, **SCAN))
    ideal, regular, listed = scans
    assert ideal.readouts is None
    change = ideal.kspace[1] - ideal.kspace[0]
    for scan in (regular, listed):
        error = float((scan.kspace - ideal.kspace).norm() / change.norm())
        print("of what a phase changes", error)
        assert error < 1e-3
        for name in ("velocity_cm_s", "blood_fraction", "volume_flow_ml_s", "magnitude"):
            assert torch.allclose(getattr(scan, name), getattr(ideal, name), rtol=1e-4, atol=1e-4)


def test_two_phases_with_one_readout_share_its_noise():
    layers, flow = patient(heartbeat=Heartbeat(900.0, beats_ms=(900.0, 460.0) * 16))
    kw = {**SCAN, "tr_ms": 9.0, "views": 8, "dummies": 600}
    noisy = acquire_volume_phase_contrast(layers, SCANNER, flow=flow, **{**kw, "noise_seed": 3})
    clean = acquire_volume_phase_contrast(layers, SCANNER, flow=flow, **kw)
    noise = (noisy.kspace - clean.kspace).flatten(3, 4)
    plan = gated_volume.plan(flow, np.ones((FRAMES, 2, NZ, N), bool), 8, 9.0 * 1e-3)
    assert np.array_equal(noisy.readouts.flatten(1).cpu().numpy(), plan.number)
    shared = 0
    for p in range(FRAMES):
        for q in range(p):
            same = plan.number[p] == plan.number[q]
            shared += int(same.sum())
            gap = (noise[p] - noise[q]).abs().amax((0, 1, 3)).numpy()
            assert (gap[same] < 1e-6 * float(clean.kspace.abs().max())).all() and (
                gap[~same] > 0
            ).all()
    level = noise.abs().square().mean().sqrt() / noisy.noise_std.mean()
    print("lines shared", shared, "noise over its level", float(level))
    assert shared > 20


def test_lines_left_out_make_the_scan_shorter_and_walls_have_a_truth():
    layers, flow = patient(heartbeat=RHYTHM, walls=Walls({"p": 0.15}))
    half = np.zeros((NZ, N), bool)
    half[:, ::2] = True
    full, part = (
        acquire_volume_phase_contrast(layers, SCANNER, flow=flow, views=VIEWS, sampling=s, **SCAN)
        for s in (None, half)
    )
    assert part.record["scan_s"] < 0.6 * full.record["scan_s"]
    assert not part.kspace[:, :, :, :, 1::2].any() and part.kspace[:, :, :, :, ::2].any()
    assert full.blood_fraction.shape == (FRAMES, NZ, N, N)
    assert (part.readouts.cpu().numpy() >= 0).all(0)[half].all() and (
        part.readouts[:, :, 1::2] == -1
    ).all()
    # The truth of a phase is the flow at the mean of its readouts, here against the mean of their flows.
    plan = gated_volume.plan(flow, np.ones((FRAMES, 2, NZ, N), bool), VIEWS, 7e-3)
    for p in range(FRAMES):
        times = np.concatenate([plan.clocks(e)[p] for e in range(2)])
        found, which = instants(times, RHYTHM, FRAMES, 7e-3)
        each = (
            torch.stack([flow.through_cm_s(state)[0] for state in found])[which]
            * 1e-2
            / layers[0].oversample ** 2
        )
        got, want = full.volume_flow_ml_s[p, 0], each.mean(0) * (FOV / N) ** 2
        print("volume flow", got.numpy(), "mean over the readouts", want.numpy())
        assert float((got / want - 1).abs().max()) < 2e-3
        assert float((each / each.mean(0) - 1).abs().max()) > 0.1


TRIPHASIC = {"p": vf.Vessel(80.0, 20.0, (0, 0, 1), shape="triphasic", reversal_cm_s=30.0)}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("walls", [None, {"p": 0.1}])
@pytest.mark.parametrize("speeds", [None, TRIPHASIC])
def test_many_instants_at_once_are_each_alone(speeds, walls, device):
    layers, _ = patient(device)
    kw = {"speeds": speeds or {"p": vf.Vessel(80.0, 20.0, (0, 0, 1))}}
    flow = vv.vessel_flow(
        layers, frames=FRAMES, heartbeat=RHYTHM, walls=None if walls is None else Walls(walls), **kw
    )
    found, _ = instants(np.arange(0.0, 24.0, 0.31), RHYTHM, FRAMES, 7e-3)
    n = len(flow.cells)
    flip = torch.linspace(0.15, 0.25, n, dtype=torch.float64, device=device)
    t1 = torch.linspace(1.5, 1.9, n, dtype=torch.float64, device=device)
    more = {"tr_s": 7e-3, "flip_rad": flip, "t1_s": t1}
    alone = torch.stack([flow.enhancement(state, **more) for state in found])
    assert float((flow.histories(found, **more) - alone).abs().max()) < 1e-6
    assert float((alone - 1).abs().max()) > 1.0
    # Those that are kept, in another order with others, are the same.
    some = [*found[7:12][::-1], found[0]]
    assert torch.equal(
        flow.histories(some, **more)[:5], flow.histories(found, **more)[7:12].flip(0)
    )
    many, at = flow.many(found)
    speed = torch.stack([flow.cell_cm_s(state) for state in found])
    assert torch.allclose(many.cell_cm_s(at).view_as(speed), speed, rtol=1e-12)


@pytest.mark.parametrize("walls", [None, Walls({"p": 0.1})])
def test_a_gradient_error_too_small_to_see_leaves_the_flow(walls):
    """It takes the way of a scan whose lines are each read on their own."""
    layers, flow = patient(heartbeat=RHYTHM, walls=walls)
    wrong = replace(SCANNER, errors=ScannerErrors(gradient_delay_us=(1e-6, 0.0, 0.0)))
    still = replace(flow, waves_cm_s=0 * flow.waves_cm_s)
    one, other = (
        acquire_volume_phase_contrast(layers, s, flow=flow, views=VIEWS, **SCAN).kspace
        - acquire_volume_phase_contrast(layers, s, flow=still, views=VIEWS, **SCAN).kspace
        for s in (SCANNER, wrong)
    )
    assert relative(other, one) < 2e-5


@pytest.mark.parametrize("device", DEVICES)
def test_the_lines_of_many_beats_together_are_those_beat_by_beat(device):
    """With walls and turbulence. A patient that moves by 1e-7 mm is summed line by line."""
    from spectramr_io.scanner_errors import Motion
    from spectramr_io.turbulence import Turbulence

    layers, _ = patient(device)
    jet = vf.Jet("p", 0.6, None, 10.0, 20.0)
    flow = vv.vessel_flow(
        layers, frames=FRAMES, speeds={"p": vf.Vessel(80.0, 20.0, (0, 0, 1))}, heartbeat=RHYTHM,
        walls=Walls({"p": 0.1}), jet=jet, turbulence=Turbulence(),
    )  # fmt: skip
    shift = np.zeros((NZ * N + 600, 3))
    shift[1::2, 0] = 1e-7
    slow = replace(SCANNER, errors=ScannerErrors(motion=Motion(shift, 0 * shift)))
    kw = {**SCAN, "views": VIEWS, "dummies": 600}
    still = replace(flow, waves_cm_s=0 * flow.waves_cm_s)
    together, one_by_one = (
        acquire_volume_phase_contrast(layers, who, flow=flow, **kw).kspace
        - acquire_volume_phase_contrast(layers, who, flow=still, **kw).kspace
        for who in (SCANNER, slow)
    )
    error = relative(together, one_by_one)
    print("together against one by one", error)
    assert error < 2e-5


@pytest.mark.parametrize(
    ("beat", "options", "match"),
    [
        (Heartbeat(900.0, beats_ms=(900.0,) * 40), {}, "beats_ms needs views"),
        (Heartbeat(900.0), {"views": 0}, "whole number of lines"),
        (Heartbeat(900.0), {"views": 2.5}, "whole number of lines"),
        (None, {"views": 4}, "needs a flow with a heartbeat"),
        (Heartbeat(900.0, gate_ms=20.0), {"views": 4}, "leave gate_ms"),
        (Heartbeat(900.0, beats_ms=(900.0,) * 5), {"views": 4}, "R waves for the 24 segments"),
        (Heartbeat(900.0), {"views": 96}, "too short for 96 lines"),
        (Heartbeat(900.0), {"views": 4, "sampling": "phases"}, "one pattern"),
    ],
)
def test_what_a_scan_of_real_beats_refuses(beat, options, match):
    layers, flow = patient(heartbeat=beat)
    if options.get("sampling"):
        rows = np.ones((FRAMES, NZ, N), bool)
        rows[1, 0, 0] = False
        options = {**options, "sampling": rows}
    with pytest.raises(ValueError, match=match):
        acquire_volume_phase_contrast(layers, SCANNER, flow=flow, **options, **SCAN)


def test_a_clock_needs_a_time_for_every_excitation():
    from spectramr_io.scanner_closed import scan_volume
    from spectramr_io.sequence_library import parsed_sequence

    layers, flow = patient(heartbeat=RHYTHM)
    with pytest.raises(ValueError, match="needs a heartbeat and frame=None"):
        replace(flow, heartbeat=None, clock_s=np.zeros(3))
    seq = parsed_sequence(
        "phase_contrast", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=SLAB, partitions=NZ, tr_ms=9.0,
        te_ms=4.0, flip_deg=12.0, dummies=600, venc_cm_s=120.0, venc_axis="z", venc_state="encoded",
    )  # fmt: skip
    with pytest.raises(ValueError, match="3 times for 96 excitations"):
        scan_volume(seq, layers, SCANNER, flow=replace(flow, clock_s=np.zeros(3)), matrix=(NZ, N, N),
                    slab_mm=SLAB, noise_seed=None, ideal_spoiling=True)  # fmt: skip
