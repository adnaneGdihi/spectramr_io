"""Flowing blood in a patient that moves: a turned patient against maps and blood drawn turned, and the closed
form against the sequence engine."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from _flow_reference import direct_sum, readouts

torch = pytest.importorskip("torch")

from spectramr_io import flow_pose, gpu, scanner_flow
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.patient_motion import Breathing, Heartbeat, Physiology, scan_moving_volume
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence, write_sequence
from spectramr_io.turbulence import Turbulence
from spectramr_io.velocity_field import VelocityField
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_wall import Walls

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, FOV, SLAB = 32, 4, 320.0, 24.0
VOXEL = FOV / N
KW = {"matrix": (NZ, N, N), "slab_mm": SLAB, "noise_seed": None}
#: Runs along x and through the slab, so that turns show in the velocity.
PATH = {"a": Path([[-60.0, 60.0, -40.0], [20.0, 40.0, 40.0]], 14.0)}


def stack(device="cpu", up_mm=0.0):
    maps = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=FOV, slices=NZ,
        slice_mm=SLAB / NZ, field_t=3.0, device=device,
    )  # fmt: skip
    path = {"a": Path(PATH["a"].points_mm + np.array([0.0, up_mm, 0.0]), PATH["a"].radius_mm)}
    return [replace(m, t2_ms=m.t2_ms.clamp(max=20.0)) for m in vv.paint_vessels(maps, path)]


def sequence(family="gradient_echo", **kw):
    args = {"tr_ms": 300.0, "te_ms": 6.0, "flip_deg": 40.0, "dummies": 60, "slice_mm": SLAB} | kw
    if family == "phase_contrast":
        args |= {
            "venc_cm_s": 60.0,
            "venc_axis": "x",
            "venc_state": "encoded",
            "venc_reference": "compensated",
        }
    return parsed_sequence(family, matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, **args)


def flow_of(layers, **kw):
    given = {
        "frames": 4,
        "speeds": {"a": vf.Vessel(40.0, 12.0, (0, 0, 1))},
        "heartbeat": Heartbeat(1130.0, 0.2),
    }
    return vv.vessel_flow(layers, **given | kw)


def moved(seq, rotation, translation, start=0):
    """A motion that takes this pose from the excitation ``start`` on."""
    n = excitations(seq)
    later = (np.arange(n) >= start)[:, None]
    return ScannerErrors(
        motion=Motion(later * np.array(translation, float), later * np.array(rotation, float))
    )


def turned(layers, flow):
    """The maps and the flow a quarter turn about z further: ``(x, y) -> (-y, x)`` on the grid of the cells."""
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels")
    quarter = lambda t: torch.rot90(t, -1, (-2, -1))  # noqa: E731
    maps = [replace(m, **{n: quarter(getattr(m, n)).contiguous() for n in names}) for m in layers]
    number = torch.arange(int(np.prod(flow.shape)), device=flow.cells.device).view(flow.shape)
    into = torch.empty_like(number).flatten()
    into[quarter(number).flatten()] = number.flatten()
    cells, order = into[flow.cells].sort()
    unit = torch.stack([-flow.unit[1], flow.unit[0], flow.unit[2]])[:, order]
    way = lambda v: None if v is None else v[:, order]  # noqa: E731
    return maps, replace(
        flow, cells=cells, unit=unit, vessel=flow.vessel[order], travel_mm=way(flow.travel_mm),
        onward_mm=way(flow.onward_mm), spread=None if flow.spread is None else flow.spread[order],
    )  # fmt: skip


def uniform(maps):
    """A scanner with one coil that sees all places alike."""
    ones = torch.ones((1, *maps.pd.shape), dtype=torch.complex64, device=maps.pd.device)
    return ScannerCondition(3.0, 1, coil_seed=None, coil_maps=ones)


def relative(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scan", [scan_volume, play_volume])
@pytest.mark.parametrize("family", ["gradient_echo", "phase_contrast"])
def test_a_turned_patient_is_one_drawn_turned(family, scan, device):
    layers, seq = stack(device), sequence(family)
    flow = flow_of(layers)
    more = {"ideal_spoiling": True} if scan is scan_volume else {"min_amplitude": 1e-5}
    kw = KW | more | {"lines": list(range(0, NZ * N, 5))}
    # Uniform fields and coils stay as they are. The middle of the grid of cells is half a voxel off the isocentre.
    scanner = uniform(layers[0])
    pose = moved(seq, (0, 0, 90.0), (-VOXEL, 0.0, 0.0))
    got = [
        scan(seq, layers, replace(scanner, errors=pose), flow=f, **kw).signal for f in (None, flow)
    ]
    maps, blood = turned(layers, flow)
    want = [scan(seq, maps, scanner, flow=f, **kw).signal for f in (None, blood)]
    still, moves = relative(got[0], want[0]), relative(got[1] - got[0], want[1] - want[0])
    wrong = scan(seq, maps, scanner, flow=replace(blood, unit=-blood.unit), **kw).signal
    print(f"{family}: at rest {still:.1e}, what the blood adds {moves:.1e}")
    assert still < 1e-4 and moves < 1e-5
    assert relative(wrong - want[0], want[1] - want[0]) > 0.1, "the test sees the direction"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["laminar", "turbulence", "walls", "irregular"])
def test_the_closed_form_is_the_engine_in_a_patient_that_moves(case, device):
    layers, seq, kw = stack(device), sequence("phase_contrast"), {}
    if case == "turbulence":
        kw = {"jet": vf.Jet("a", 0.3), "turbulence": Turbulence()}
    if case == "walls":
        kw = {"walls": Walls({"a": 0.15})}
    if case == "irregular":
        kw = {"heartbeat": Heartbeat(900.0, beats_ms=(900.0, 600.0, 1200.0) * 40)}
    flow, n = flow_of(layers, **kw), excitations(seq)
    drift = np.repeat(np.linspace(0, 1, 3), -(-n // 3))[:n, None]
    motion = Motion(drift * np.array([4.0, -3.0, 2.0]), drift * np.array([3.0, -5.0, 8.0]))
    scanner = ScannerCondition(3.0, 2, coil_seed=1, errors=ScannerErrors(motion=motion))
    lines = {"lines": list(range(0, NZ * N, 43))}
    a = [
        scan_volume(seq, layers, scanner, flow=f, ideal_spoiling=True, **KW, **lines).signal
        for f in (None, flow)
    ]
    b = [
        play_volume(seq, layers, scanner, flow=f, min_amplitude=1e-5, **KW, **lines).signal
        for f in (None, flow)
    ]
    still = scan_volume(
        seq, layers, replace(scanner, errors=None), flow=flow, ideal_spoiling=True, **KW, **lines
    ).signal
    print(case, relative(a[1] - a[0], b[1] - b[0]), "motion changes", relative(still, a[1]))
    assert relative(a[1] - a[0], b[1] - b[0]) < 5e-5 and relative(still, a[1]) > 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("played", [False, True])
def test_a_tilted_patient_against_a_sum_over_its_blood(played, device):
    """Turned by 20, -15 and 30 degrees: points at ``R r + d`` that move with ``R v``, under gradients integrated from
    the text of the file; the moment of every sample counts."""
    layers = stack(device)
    flow = flow_of(layers, frames=1, heartbeat=None, inflow=False)
    own = torch.zeros(int(np.prod(flow.shape)), device=device)
    own[flow.cells] = 1.0
    layers = [
        replace(m, pd=pd, t2_ms=torch.full_like(m.t2_ms, 20.0), ppm=0 * m.ppm)
        for m, pd in zip(layers, own.view(flow.shape), strict=True)
    ]
    args = {
        "matrix": (N, N), "fov_mm": (FOV, FOV), "partitions": NZ, "slice_mm": SLAB, "tr_ms": 300.0, "te_ms": 6.0,
        "flip_deg": 40.0, "venc_cm_s": 60.0, "venc_axis": "z", "venc_state": "encoded",
    }  # fmt: skip
    seq = parsed_sequence("phase_contrast", dummies=60, **args)
    angles, shift = (20.0, -15.0, 30.0), (6.0, -4.0, 3.0)
    scanner = replace(uniform(layers[0]), errors=moved(seq, angles, shift))
    more = {"min_amplitude": 1e-5} if played else {"ideal_spoiling": True}
    lines = np.arange(2 * N, 3 * N, 3)
    scan = play_volume if played else scan_volume
    got = scan(seq, layers, scanner, flow=flow, lines=lines.tolist(), **KW, **more).signal
    k, m1, t = (v[lines] for v in readouts(write_sequence("phase_contrast", dummies=0, **args)))
    layer, row, col = np.unravel_index(flow.cells.cpu().numpy(), flow.shape)
    y, x = (v.cpu().numpy() for v in vf._positions(layers[0]))
    a, b, c = np.radians(angles)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    turn, v = rz @ ry @ rx, flow.velocity(None).cpu().numpy() * 1e-2
    where = np.stack([x[row, col], y[row, col], (layer - NZ // 2) * SLAB / NZ]) * 1e-3
    there = turn @ where + np.array(shift)[:, None] * 1e-3
    q = k @ turn  # the cells, boxes along z, turn with the patient
    fade = np.exp(-t / 0.02) * np.sinc(q[..., 2] * SLAB / NZ * 1e-3)
    sums = [(direct_sum(k, m1, there, u, 1.0) * fade).ravel() for u in (turn @ v, v)]
    signal = got.cpu().numpy().ravel()
    off = [
        np.linalg.norm(signal - np.vdot(s, signal) / np.vdot(s, s) * s) / np.linalg.norm(signal)
        for s in sums
    ]
    print(f"against the sum {off[0]:.1e}, with the velocity left unturned {off[1]:.2f}")
    assert off[0] < 5e-5 and off[1] > 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_blood_goes_with_the_breath(device):
    """Two phases of the breath: each readout is that of the vessel where the phase has it."""
    seq, scanner, beat = sequence(), ScannerCondition(3.0, 2, coil_seed=1), Heartbeat(1130.0, 0.2)
    body = Physiology(Breathing(4.1), beat)
    places = [stack(device, 3.0 * i) for i in range(4)]
    flows = [flow_of(m, heartbeat=beat) for m in places]
    at = lambda phase: round(phase[0] * 3)  # noqa: E731
    kw = KW | {"ideal_spoiling": True}
    render = lambda phase: places[at(phase)]  # noqa: E731
    got = scan_moving_volume(
        seq, render, scanner, body, flow=lambda phase: flows[at(phase)], **kw
    ).signal
    still = [
        scan_volume(seq, m, scanner, flow=f, **kw).signal
        for m, f in zip(places, flows, strict=True)
    ]
    rows = lambda s: s.unflatten(1, (NZ * N, -1))  # noqa: E731
    apart = torch.stack([(rows(got) - rows(s)).abs().amax((0, 2)) for s in still])
    print("lines of each place", torch.bincount(apart.argmin(0), minlength=4).tolist())
    assert float(apart.amin(0).max() / got.abs().max()) < 1e-6
    assert (torch.bincount(apart.argmin(0), minlength=4) > 0).sum() >= 3
    with pytest.raises(ValueError, match="heartbeat of the physiology"):
        scan_moving_volume(
            seq, render, scanner, body, flow=lambda p: replace(flows[at(p)], heartbeat=None), **kw
        )
    with pytest.raises(TypeError, match="function of the phase"):
        scan_moving_volume(seq, render, scanner, body, flow=flows[0], **kw)


def test_a_patient_at_rest_pose_is_the_scan_without_motion():
    layers, seq = stack(), sequence()
    flow, scanner = flow_of(layers), ScannerCondition(3.0, 2, coil_seed=1)
    kw = KW | {"ideal_spoiling": True}
    run = lambda who: [scan_volume(seq, layers, who, flow=f, **kw).signal for f in (None, flow)]  # noqa: E731
    want = run(scanner)
    # It moves only while no line is read, and the first excitations are dummies.
    n = excitations(seq)
    first = (np.arange(n) < 5)[:, None] * np.array([1.0, 0.0, 0.0])
    errors = ScannerErrors(motion=Motion(first, 0 * first))
    got = run(replace(scanner, errors=errors))
    print("what the blood adds", relative(got[1] - got[0], want[1] - want[0]))
    assert relative(got[1] - got[0], want[1] - want[0]) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_a_slice_that_turns_in_its_plane(device):
    maps = stack(device)[1]
    seq = parsed_sequence(
        "phase_contrast", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=SLAB / NZ, tr_ms=300.0, te_ms=6.0,
        flip_deg=40.0, venc_cm_s=60.0, venc_axis="x", venc_state="encoded", venc_reference="compensated",
        dummies=20,
    )  # fmt: skip
    v = torch.zeros((1, 3, *maps.pd.shape), device=device)
    own = maps.labels == maps.label_names.index("blood")
    v[0, 0][own], v[0, 1][own], v[0, 2][own] = 25.0, 7.0, 10.0
    scanner = uniform(maps)
    pose = replace(scanner, errors=moved(seq, (0, 0, 90.0), (-VOXEL, 0.0, 0.0)))
    kw = {"matrix": (N, N), "noise_seed": None, "min_amplitude": 1e-5}
    got = play(seq, replace(maps, flow=VelocityField(v)), pose, **kw).signal
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels")
    quarter = lambda t: torch.rot90(t, -1, (-2, -1)).contiguous()  # noqa: E731
    drawn = replace(maps, flow=None, **{n: quarter(getattr(maps, n)) for n in names})
    field = quarter(torch.stack([-v[:, 1], v[:, 0], v[:, 2]], 1))
    want = play(seq, replace(drawn, flow=VelocityField(field)), scanner, **kw).signal
    still = play(seq, drawn, scanner, **kw).signal
    print("slice", relative(got - still, want - still))
    assert relative(got - still, want - still) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_a_phase_contrast_cine_of_a_patient_that_moves(device):
    layers = stack(device)
    flow = flow_of(layers)
    kw = {
        "flow": flow, "matrix": (NZ, N, N), "slab_mm": SLAB, "venc_cm_s": 60.0, "tr_ms": 300.0, "te_ms": 6.0,
        "flip_deg": 40.0, "noise_seed": None, "axes": ("z",), "dummies": 60,
    }  # fmt: skip
    n = 60 + NZ * N
    drift = np.linspace(0, 1, n)[:, None]
    motion = Motion(drift * np.array([6.0, 0.0, 0.0]), drift * np.array([0.0, 0.0, 10.0]))
    scanner = ScannerCondition(3.0, 2, coil_seed=1)
    still = acquire_volume_phase_contrast(layers, scanner, **kw)
    got = acquire_volume_phase_contrast(
        layers, replace(scanner, errors=ScannerErrors(motion=motion)), **kw
    )
    # Each phase is the scan of its own flow in the same poses.
    seq = parsed_sequence(
        "phase_contrast", matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, slice_mm=SLAB, tr_ms=300.0, te_ms=6.0,
        flip_deg=40.0, dummies=60, venc_cm_s=60.0, venc_axis="z", venc_state="encoded", venc_reference="compensated",
    )  # fmt: skip
    scanner = replace(scanner, errors=ScannerErrors(motion=motion))
    flow = replace(flow, placed_s=got.record["velocity_at_s"])
    for phase in range(flow.frames):
        one = scan_volume(
            seq, layers, scanner, flow=replace(flow, frame=phase), ideal_spoiling=True, **KW
        ).signal
        assert relative(got.kspace[phase, 1].flatten(1), one) < 1e-6
    assert torch.equal(got.velocity_cm_s, still.velocity_cm_s), "the truth is that of the patient"
    assert relative(got.kspace, still.kspace) > 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["laminar", "turbulence", "walls", "irregular"])
def test_few_poses_are_summed_as_patients_at_rest(case, device, monkeypatch):
    """A patient that moves twice, in and through the plane: each pose at once against line by line."""
    layers, kw = stack(device), {}
    if case == "turbulence":
        kw = {"jet": vf.Jet("a", 0.3), "turbulence": Turbulence()}
    if case == "walls":
        kw = {"walls": Walls({"a": 0.15})}
    if case == "irregular":
        beats = tuple(np.random.default_rng(4).choice([820.0, 700.0, 950.0, 600.0, 1000.0], 90))
        kw = {"heartbeat": Heartbeat(850.0, 0.2, beats_ms=beats, before=2)}
    flow, seq = flow_of(layers, **kw), sequence("phase_contrast")
    step = np.digitize(np.arange(excitations(seq)), [100, 150])[:, None]
    motion = Motion(step * np.array([4.0, -3.0, 2.0]), step * np.array([3.0, -5.0, 8.0]))
    b0 = torch.linspace(-40.0, 40.0, layers[0].pd.shape[1], device=device).expand(
        layers[0].pd.shape
    )
    scanner = ScannerCondition(
        3.0, 2, coil_seed=1, b0_hz=b0.contiguous(), errors=ScannerErrors(motion=motion)
    )
    calls, per_line = [], flow_pose.line_changes
    monkeypatch.setattr(scanner_flow, "line_changes", lambda *a: calls.append(1) or per_line(*a))
    monkeypatch.setattr(flow_pose, "_LINES", 1)
    run = lambda f: scan_volume(seq, layers, scanner, flow=f, ideal_spoiling=True, **KW).signal  # noqa: E731
    got, still = run(flow), run(None)
    assert not calls
    monkeypatch.setattr(flow_pose, "_LINES", 10**9)
    want = run(flow)
    assert calls
    print(case, "what the blood adds", relative(got - still, want - still))
    assert relative(got - still, want - still) < 2e-6
