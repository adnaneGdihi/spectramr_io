"""Flowing blood in ``scan_volume`` and ``play_volume``: each against the other and the slice."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from _flow_reference import direct_sum, readouts, seen_sum

torch = pytest.importorskip("torch")

from spectramr_io import gpu, scanner_flow
from spectramr_io import patient_motion as pm
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.digitiser import Digitiser
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_closed import scan_flows, scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence, write_sequence
from spectramr_io.velocity_field import VelocityField

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, FOV, SLAB = 32, 4, 320.0, 24.0
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
KW = {"matrix": (NZ, N, N), "slab_mm": SLAB, "noise_seed": None}
SPEEDS = {"aorta": vf.Vessel(20.0, 8.0, (0, 0, -1)), "vena_cava": vf.Vessel(9.0, 6.0, (0, 0, 1))}


def gradient_echo(**kw):
    # A long TR and a short T2 leave nothing across the beam of the next pulse: the closed form holds.
    args = {"tr_ms": 300.0, "te_ms": 5.0, "flip_deg": 40.0, "dummies": 60, "slice_mm": SLAB} | kw
    return parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, **args)


def stack(device="cpu", slices=NZ, dz=SLAB / NZ):
    spec = pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0)
    maps = render_volume(
        spec, matrix=N, fov_mm=FOV, slices=slices, slice_mm=dz, field_t=3.0, device=device
    )
    return [replace(m, t2_ms=m.t2_ms.clamp(max=20.0)) for m in maps]


def blood(layers, **kw):
    return vv.vessel_flow(layers, frames=4, speeds=SPEEDS, **kw)


def relative(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("device", DEVICES)
def test_a_flow_of_zero_is_the_scan_without_flow_to_the_bit(device):
    layers, seq = stack(device), gradient_echo()
    flow = blood(layers)
    rest = replace(flow, waves_cm_s=0 * flow.waves_cm_s)
    off = replace(flow, inflow=False, velocity_phase=False)
    scanners = [
        SCANNER, replace(SCANNER, digitiser=Digitiser(bits=12)),
        replace(SCANNER, errors=ScannerErrors(gradient_delay_us=(2.0, 1.0, 0.0))),
    ]  # fmt: skip
    ran = 0
    for scanner in scanners:
        for seed in (None, 5):
            kw = KW | {"noise_seed": seed}
            want = scan_volume(seq, layers, scanner, **kw)
            for given in (rest, off):
                got = scan_volume(seq, layers, scanner, flow=given, **kw)
                assert (
                    torch.equal(got.signal, want.signal) and (got.noise_std == want.noise_std).all()
                )
                ran += 1
            assert not torch.equal(
                scan_volume(seq, layers, scanner, flow=flow, **kw).signal, want.signal
            )
    want = play_volume(seq, layers, SCANNER, min_amplitude=1e-3, **(KW | {"noise_seed": 5}))
    got = play_volume(
        seq, layers, SCANNER, min_amplitude=1e-3, flow=rest, **(KW | {"noise_seed": 5})
    )
    assert torch.equal(got.signal, want.signal)
    print(f"{ran + 1} scans with a flow of zero ran on {device}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "case", ["steady", "beat", "rhythm", "turns", "delay", "no_inflow", "plug"]
)
def test_the_closed_form_changes_what_the_engine_changes(device, case):
    """Two sums over the moving cells: direct, and the sequence engine with weighted coils."""
    layers, seq, scanner = stack(device), gradient_echo(), SCANNER
    flow = blood(layers, profile="plug" if case == "plug" else "laminar")
    if case == "beat":
        flow = replace(flow, heartbeat=Heartbeat(1130.0, 0.2))
    if case == "rhythm":
        beats = {"beats_ms": (900.0, 500.0, 1300.0) * 40, "strengths": (1.0, 0.5, 1.0) * 40}
        flow = replace(flow, heartbeat=Heartbeat(900.0, before=1, **beats))
    if case == "turns":
        speeds = {"aorta": vf.Vessel(20.0, -15.0, (0, 0, -1))}
        flow = vv.vessel_flow(layers, frames=4, speeds=speeds, heartbeat=Heartbeat(1130.0, 0.2))
        assert flow.waves_cm_s.min() < -5.0
    if case == "no_inflow":
        flow = replace(flow, inflow=False)
    if case == "delay":
        b0 = torch.linspace(-60, 60, 2 * N, device=device).expand(2 * N, 2 * N).contiguous()
        scanner = replace(
            scanner, b0_hz=b0, errors=ScannerErrors(gradient_delay_us=(3.0, 2.0, 1.0))
        )
    lines = list(range(0, NZ * N, 7))
    kw = KW | {"lines": lines}
    closed = [scan_volume(seq, layers, scanner, flow=f, **kw).signal for f in (None, flow)]
    engine = [
        play_volume(seq, layers, scanner, flow=f, min_amplitude=1e-5, **kw).signal
        for f in (None, flow)
    ]
    assert relative(engine[1], engine[0]) > 2e-3, "the flow shows"
    assert relative(closed[1] - closed[0], engine[1] - engine[0]) < 2e-5


def test_a_second_scan_with_another_flip_angle_has_its_own_history():
    layers = stack("cpu")
    fresh = lambda: blood(layers, heartbeat=Heartbeat(900.0))  # noqa: E731
    seqs = [gradient_echo(flip_deg=f) for f in (15.0, 40.0)]
    scan = lambda s, f: scan_volume(s, layers, SCANNER, flow=f, **KW).signal  # noqa: E731
    kept, want = fresh(), [scan(s, fresh()) for s in seqs]
    assert not torch.equal(*want)
    for i in (0, 1, 0):
        assert torch.equal(scan(seqs[i], kept), want[i])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["closed", "played"])
@pytest.mark.parametrize("leaves", [False, True, "turned"])
def test_moving_blood_is_the_sum_over_its_cells_with_the_moment_of_every_sample(
    leaves, method, device
):
    """Against gradients integrated from the text of the file: blood in the plane is displaced along
    the readout by its velocity times the echo time, and is lost where that is out of the image."""
    ends, speed = (
        ([[-20, -30, -20], [140, 20, 20]], 120.0)
        if leaves is True
        else ([[-60, -30, -20], [60, 20, 20]], -60.0 if leaves else 60.0)
    )
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=16, fov_mm=200.0, slices=4,
        slice_mm=6.0, field_t=3.0, device=device,
    )  # fmt: skip
    layers = vv.paint_vessels(layers, {"p": vv.Path(ends, 14.0)})
    flow = vv.vessel_flow(
        layers,
        frames=1,
        profile="plug",
        speeds={"p": vf.Vessel(speed, speed, (0, 0, 1))},
        inflow=False,
    )
    blood = (flow.on_grid(0) != 0).any(0)
    layers = [
        replace(m, pd=own.float(), t2_ms=torch.full_like(m.t2_ms, 20.0), ppm=0 * m.ppm)
        for m, own in zip(layers, blood, strict=True)
    ]
    kw = {"matrix": (16, 16), "fov_mm": (200.0, 200.0), "slice_mm": 24.0, "partitions": 4}
    kw |= {"tr_ms": 300.0, "te_ms": 6.0, "flip_deg": 40.0}
    ones = torch.ones((1, 32, 32), dtype=torch.complex64, device=device)
    scanner = ScannerCondition(3.0, 1, coil_seed=None, coil_maps=ones)
    run = scan_volume if method == "closed" else partial(play_volume, min_amplitude=1e-5)
    got = run(
        parsed_sequence("gradient_echo", dummies=60, **kw), layers, scanner, flow=flow,
        matrix=(4, 16, 16), slab_mm=24.0, noise_seed=None,
    ).signal.cpu().numpy().ravel()  # fmt: skip
    k, m1, t = readouts(write_sequence("gradient_echo", dummies=0, **kw))
    layer, row, col = np.unravel_index(flow.cells.cpu().numpy(), flow.shape)
    y, x = (v.cpu().numpy() for v in vf._positions(layers[0]))
    where = np.stack([x[row, col], y[row, col], (layer + 0.5 - 2 - 0.5) * 6.0]) * 1e-3
    v = flow.velocity(0).cpu().numpy() * 1e-2
    # T2 decays over the samples as at rest; a cell is a box along z and a point in the plane.
    fade = np.exp(-t / 0.02) * np.sinc(k[..., 2] * 6e-3)
    edge = (-106.25e-3, 93.75e-3)  # pixel 8 of 16 is the middle
    own = lambda m: (seen_sum(k, m, t, where, v, edge) * fade).ravel()  # noqa: E731
    want, middle = own(m1), own(np.repeat(m1[:, 8:9], 16, 1))
    scale = np.vdot(want, got) / np.vdot(want, want)
    assert abs(np.angle(scale)) < 1e-3
    assert np.linalg.norm(got - scale * want) < 1e-3 * np.linalg.norm(got)
    assert np.linalg.norm(want - middle) > 0.1 * np.linalg.norm(want), "the test can see it"
    if leaves is True:
        folded = (direct_sum(k, m1, where, v, 1.0) * fade).ravel()
        assert np.linalg.norm(want - folded) > 0.1 * np.linalg.norm(want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", ["b0", "t2", "t2_prime", "spread", "all"])
def test_a_few_cells_unlike_the_others_are_in_the_fit(monkeypatch, device, which):
    """The sum in tiles against that line by line, which has no fit."""
    layers = stack(device)
    flow = vv.vessel_flow(
        layers, frames=1, heartbeat=None, speeds={"aorta": vf.Vessel(60.0, 60.0, (0, 0, -1))}
    )
    flow, shape = replace(flow, frame=0), (len(layers), *layers[0].pd.shape)
    some = flow.cells[torch.arange(7, len(flow.cells), max(1, len(flow.cells) // 5), device=device)]

    def few(usual, other, name):
        out = torch.full((int(np.prod(shape)),), usual, device=device)
        if which in (name, "all"):
            out[some] = other
        return out.view(shape)

    if which in ("t2", "all"):
        t2 = torch.stack([m.t2_ms for m in layers]).flatten()
        t2[some] = 3.0
        layers = [replace(m, t2_ms=v) for m, v in zip(layers, t2.view(shape), strict=True)]
    spread = few(0.0, 60.0, "spread").expand(3, *shape).contiguous()
    scanner = replace(SCANNER, b0_hz=few(0.0, 2000.0, "b0"), b0_spread_hz=spread)
    kw = {
        "matrix": (NZ, N, N), "slab_mm": SLAB, "noise_seed": None, "ideal_spoiling": True,
        "t2_prime_ms": few(1e3, 4.0, "t2_prime"),
    }  # fmt: skip
    seq = gradient_echo(dwell_us=60.0, te_ms=8.0)
    still = scan_volume(seq, layers, scanner, **kw).signal
    got = scan_volume(seq, layers, scanner, flow=flow, **kw).signal
    monkeypatch.setattr(scanner_flow, "lines_of", lambda *_: None)
    want = scan_volume(seq, layers, scanner, flow=flow, **kw).signal
    print(which, relative(got - still, want - still))
    assert relative(got - still, want - still) < 3e-5


def test_a_slab_of_one_layer_is_the_slice_with_a_velocity_field():
    maps = stack(slices=1, dz=8.0)
    seq = parsed_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=300.0, te_ms=5.0,
        flip_deg=40.0, dummies=60,
    )  # fmt: skip
    flow = blood(maps)
    field = VelocityField(torch.stack([flow.on_grid(f)[:, 0] for f in range(4)]))
    still = play(seq, maps[0], SCANNER, matrix=(N, N), noise_seed=None, min_amplitude=1e-5).signal
    want = play(
        seq, replace(maps[0], flow=field), SCANNER, matrix=(N, N), noise_seed=None,
        min_amplitude=1e-5,
    ).signal  # fmt: skip
    kw = {"matrix": (1, N, N), "slab_mm": 8.0, "noise_seed": None}
    got = scan_volume(seq, maps, SCANNER, flow=flow, **kw).signal
    assert relative(want, still) > 0.02
    # The slice takes one T1 for all its blood, a volume that of each cell; here they are the same.
    assert relative(got - scan_volume(seq, maps, SCANNER, **kw).signal, want - still) < 2e-4


def test_blood_is_bright_where_it_enters():
    layers = stack(slices=8, dz=6.0)
    seq = parsed_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=48.0, partitions=8, tr_ms=10.0,
        te_ms=5.0, flip_deg=25.0, dummies=400,
    )  # fmt: skip
    flow = vv.vessel_flow(layers, frames=4, profile="plug", heartbeat=Heartbeat(900.0))
    kw = {"matrix": (8, N, N), "slab_mm": 48.0, "noise_seed": None, "ideal_spoiling": True}
    scanner = replace(SCANNER, n_coils=1, coil_seed=None)
    images = []
    for f in (None, replace(flow, velocity_phase=False)):
        k = scan_volume(seq, layers, scanner, flow=f, **kw).signal.reshape(8, N, N)
        dims = (0, 1, 2)
        k = torch.fft.ifftshift(k, dim=dims)
        images.append(torch.fft.fftshift(torch.fft.ifftn(k, norm="ortho"), dim=dims).abs())
    names = list(flow.record["vessels"])
    share = torch.zeros(8, 2 * N, 2 * N)
    share.view(-1)[flow.cells[flow.vessel == names.index("aorta")]] = 1
    row, col = divmod(int(share.sum(0).argmax()), 2 * N)
    gain = (images[1] / images[0])[:, row // 2, col // 2]
    # The aorta runs down: fresh at the top, and saturated on its way.
    assert gain[7] > 1.5 * gain[1] and gain[7] > 2.0


def test_scans_of_many_phases_share_the_object_at_rest():
    layers, seq = stack(), gradient_echo()
    flow = blood(layers, heartbeat=Heartbeat(900.0))
    phases = [replace(flow, frame=f) for f in range(flow.frames)]
    seeds = [3, None, 5, 6]
    got = scan_flows(seq, layers, SCANNER, phases, seeds, matrix=KW["matrix"], slab_mm=SLAB)
    for one, f, seed in zip(got, phases, seeds, strict=True):
        want = scan_volume(seq, layers, SCANNER, flow=f, **(KW | {"noise_seed": seed}))
        assert torch.equal(one.signal, want.signal)
    assert not torch.equal(got[1].signal, got[2].signal)


def test_a_flow_of_other_layers_is_refused():
    layers, seq = stack(), gradient_echo()
    flow = blood(layers)
    other = render_volume(
        pt.PatientSpec("abdomen", "healthy", 5), matrix=N, fov_mm=FOV, slices=NZ, slice_mm=SLAB / NZ,
        field_t=3.0,
    )  # fmt: skip
    for given in (list(other), layers[::-1]):
        for image in (scan_volume, play_volume):
            with pytest.raises(ValueError, match="the flow is of the layers"):
                image(seq, given, SCANNER, flow=flow, **KW)
    # A flow made by hand has no record; it may move blood only.
    bare = [replace(m, labels=torch.zeros_like(m.labels)) for m in layers]
    with pytest.raises(ValueError, match="not blood"):
        scan_volume(seq, bare, SCANNER, flow=replace(flow, record={}), **KW)
    with pytest.raises(ValueError, match="follow each other upwards"):
        vv.vessel_flow(layers[::-1])


def test_a_flow_of_other_vessels_or_another_slab_is_refused():
    speeds = {"p": vf.Vessel(40.0, 40.0, (0, 0, 1))}
    path = [[0, -20, -60], [0, -20, 60]]
    thin, wide = (
        [
            replace(m, t2_ms=m.t2_ms.clamp(max=20.0))
            for m in vv.paint_vessels(stack(), {"p": vv.Path(path, r)})
        ]
        for r in (12.0, 16.0)
    )
    flow, seq = vv.vessel_flow(thin, frames=1, speeds=speeds), gradient_echo()
    other = gradient_echo(slice_mm=2 * SLAB)
    for image in (scan_volume, play_volume):
        image(seq, thin, SCANNER, flow=flow, **KW)
        with pytest.raises(ValueError, match="the flow is of the layers"):
            image(seq, wide, SCANNER, flow=flow, **KW)
        with pytest.raises(ValueError, match="excites a slab of"):
            image(other, thin, SCANNER, flow=flow, **KW)
        image(other, thin, SCANNER, **KW)


def test_what_is_not_modelled_is_refused_by_name():
    layers, seq = stack(), gradient_echo(dummies=2)
    flow = blood(layers)
    count = excitations(seq)
    moved = Motion(np.full((count, 3), 1.0), np.zeros((count, 3)))
    train = parsed_sequence(
        "fast_spin_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=SLAB, partitions=NZ,
        tr_ms=2000.0, te_ms=40.0, echo_train=8, echo_spacing_ms=10.0, dummies=1,
    )  # fmt: skip
    echo = parsed_sequence(
        "spin_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=SLAB, tr_ms=2000.0, te_ms=40.0,
        dummies=1, dwell_us=20.0,
    )  # fmt: skip
    errors = lambda **kw: replace(SCANNER, errors=ScannerErrors(**kw))  # noqa: E731
    bent = GradientNonlinearity(x={"x3-3xy2": 2.0})
    for image in (scan_volume, play_volume):
        for given, scanner, move, match in (
            (train, SCANNER, flow, "fast spin echo"),
            (echo, SCANNER, flow, "spin echo"),
            (seq, errors(motion=moved), flow, "motion"),
            (seq, errors(gradient_nonlinearity=bent), flow, "gradient_nonlinearity"),
            (seq, errors(slice_profile="bloch"), flow, "slice_profile"),
            (seq, SCANNER, replace(flow, shape=(NZ, N, 4 * N)), "stack"),
        ):
            with pytest.raises(ValueError, match=match):
                image(given, layers, scanner, flow=move, **KW)
        with pytest.raises(TypeError, match="VolumeFlow"):
            image(seq, layers, SCANNER, flow=3, **KW)
        with pytest.raises(ValueError, match="flow="):
            image(seq, [replace(m, flow=flow) for m in layers], SCANNER, **KW)
        with pytest.raises(ValueError, match="after the lines"):
            image(seq, layers, SCANNER, flow=flow, lines=[1], **(KW | {"noise_seed": 1}))
    with pytest.raises(ValueError, match="scan_moving_volume: flow"):
        pm.scan_moving_volume(
            seq, lambda s: layers, SCANNER, pm.Physiology(), noise_seed=None, flow=flow,
            matrix=KW["matrix"], slab_mm=SLAB,
        )  # fmt: skip


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_cpu_and_cuda_agree():
    seq, out = gradient_echo(), []
    for device in DEVICES:
        layers = stack(device)
        scanner = replace(SCANNER, coil_seed=None, n_coils=1)
        flow = blood(layers, heartbeat=Heartbeat(900.0))
        out.append(scan_volume(seq, layers, scanner, flow=flow, **KW).signal.cpu())
    assert relative(out[1], out[0]) < 2e-6
