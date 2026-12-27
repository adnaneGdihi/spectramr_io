"""Arteries that widen with the beat: the volume of blood in every state, continuity, the history of blood
followed point by point, and the scan against the sequence engine and against a lumen drawn wider."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.beat_ways import paces
from spectramr_io.net_volume import paint_nets
from spectramr_io.patient_motion import Heartbeat, heart_state
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.turbulence import Turbulence
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_wall import LUMEN, STRAIN, TISSUE, Walls, distension
from spectramr_io.volume_flow import instants
from spoiled_history import rested

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, FOV, SLAB = 32, 4, 320.0, 24.0
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
BEAT = Heartbeat(900.0)
TILTED = Path([[30.0, -60.0, -100.0], [80.0, -60.0, 100.0]], 18.0)


def stack(device="cpu", slices=NZ, dz=SLAB / NZ, n=N):
    maps = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=n, fov_mm=FOV, slices=slices,
        slice_mm=dz, field_t=3.0, device=device,
    )  # fmt: skip
    return [replace(m, t2_ms=m.t2_ms.clamp(max=20.0)) for m in maps]


def made(kind, device="cpu", profile="laminar", strain=0.1, frames=8, turbulence=None, **kw):
    """``(layers, flow, name)`` of one artery with moving walls."""
    layers = stack(device, 8, 6.0, 64)
    name, jet = "aorta", None
    if kind != "drawn":
        name = "a"
        path = {"a": TILTED}
        layers = vv.paint_vessels(layers, path) if kind == "path" else paint_nets(
            layers, {"a": VesselNet(path)}
        )  # fmt: skip
    if turbulence is not None:
        jet = vf.Jet(name, 0.3, centre_mm=-10.0 if kind == "drawn" else None, length_mm=30.0)
    speeds = {name: vf.Vessel(60.0, 15.0, (0, 0, -1 if kind == "drawn" else 1))}
    flow = vv.vessel_flow(
        layers, frames=frames, profile=profile, speeds=speeds, heartbeat=BEAT, jet=jet,
        turbulence=turbulence, walls=None if strain is None else Walls({name: strain}), **kw,
    )  # fmt: skip
    return layers, flow, name


def carried(flow, name, frame):
    """``(layer,)`` what crosses the middle of each layer, in speed times cells, and the blood in it, in cells."""
    own, size = list(flow.record["vessels"]).index(name), math.prod(flow.shape[1:])
    through, held = np.zeros(flow.shape[0]), np.zeros(flow.shape[0])
    for f in (flow, None if flow.wall is None else flow.taken()):
        if f is None:
            continue
        here = f.vessel == own
        v = f.velocity(frame)[2].double()
        share = torch.ones_like(v)
        if f.wall is not None:
            share = torch.where(f.wall.kind == TISSUE, 0.0, f.wall.share(f.vessel, frame))
        layer = (f.cells // size)[here]
        for out, what in ((through, v * share), (held, share)):
            out += torch.bincount(layer, what[here], minlength=len(out)).cpu().numpy()
    return through, held


def test_the_distension_is_a_smooth_curve_of_the_beat():
    c = np.linspace(0, 1, 2001)
    value, slope = distension(c)
    assert value.min() == pytest.approx(0, abs=1e-12) and value.max() == pytest.approx(1)
    assert value[0] == pytest.approx(value[-1], abs=1e-12) and c[value.argmax()] == pytest.approx(
        0.3
    )
    inside = np.abs(c - 0.3) > 2e-3
    assert np.allclose(np.gradient(value, c)[inside][1:-1], slope[inside][1:-1], atol=0.02)
    assert STRAIN["aorta"] == 0.062 and pytest.approx((1 + STRAIN["common_carotid"]) ** 2) == 1.151


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["drawn", "path", "net"])
@pytest.mark.parametrize("strain", [0.02, 0.1, 0.3])
def test_blood_and_the_tissue_it_replaces_fill_the_same_cells_in_every_state(kind, strain, device):
    _, flow, name = made(kind, device, strain=strain)
    own, taken = list(flow.record["vessels"]).index(name), flow.taken()
    ring = flow.wall.kind == TISSUE
    assert torch.equal(flow.cells[ring], taken.cells)
    assert len(torch.unique(taken.cells)) == len(taken.cells)
    cava = list(flow.record["vessels"]).index("vena_cava")
    assert not (taken.vessel == cava).any(), "a vein keeps its walls"
    lumen, here = int(((flow.wall.kind == LUMEN) & (flow.vessel == own)).sum()), taken.vessel == own
    for f in range(flow.frames):
        blood, tissue = taken.wall.share(taken.vessel, f), flow.wall.share(flow.vessel, f)[ring]
        assert torch.allclose(blood + tissue, torch.ones_like(blood), atol=1e-12)
        want = (1 + strain * distension((f + 0.5) / flow.frames)[0]) ** 2 - 1
        assert float(blood[here].sum()) == pytest.approx(lumen * want, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("profile", ["laminar", "plug"])
@pytest.mark.parametrize("kind", ["drawn", "path", "net"])
def test_a_layer_keeps_the_blood_that_does_not_leave_it(kind, profile, device):
    """Volume flow in less volume flow out is the growth of the lumen, in every layer and phase."""
    _, flow, name = made(kind, device, profile)
    _, stiff, _ = made(kind, device, profile, strain=None)
    sign = -1 if kind == "drawn" else 1
    worst, small = 0.0, []
    for f in range(flow.frames):
        (q, _), (q0, held0) = carried(flow, name, f), carried(stiff, name, f)
        z = np.arange(8) - 4.0
        rate = flow.wall.rate[list(flow.record["vessels"]).index(name), f]
        growth = rate * held0.mean() * 0.6  # cells / s times cm between layers
        slope = np.polyfit(z, q, 1)[0] - np.polyfit(z, q0, 1)[0]
        small.append((slope, -growth))
        # At the place where the table gives the flow it is that of a stiff vessel.
        if kind != "net":
            middle = np.interp(0.0 if kind == "drawn" else -0.5, z, q) / np.interp(-0.5, z, q0)
            worst = max(worst, abs(middle - 1) if kind != "drawn" else abs(q[4] / q0[4] - 1))
    got, want = np.array(small).T
    print(
        kind, profile, "slope", np.round(got, 1), "growth", np.round(want, 1), f"flow {worst:.1e}"
    )
    assert np.abs(got - want).max() < 0.08 * np.abs(want).max()
    assert worst < 0.03 and sign


def walked(flow, cell, now, clock, given):
    """The mean enhancement of points of ``cell``, walked back from the time ``now`` in small steps: a point keeps its
    share of the radius, moves with the parabola of the moment and loses what the wall takes up from the middle
    layer on. ``clock(t)`` is ``(share of the beat, speed on the axis in cm/s, stroke)``."""
    tr, flip, t1, step = given["tr_s"], float(given["flip_rad"][0]), float(given["t1_s"][0]), 5e-4
    own = ((flow.vessel == 0) & (flow.wall.kind == LUMEN)).nonzero()[:, 0]
    layer = (flow.cells // math.prod(flow.shape[1:])).numpy()
    carry, strain = stiff_axis(flow, own, layer)[layer[cell]], float(flow.wall.strain[0])
    area = lambda t: (1 + strain * clock(t)[2] * distension(clock(t)[0])[0]) ** 2  # noqa: E731
    times = now - (np.arange(1200 * round(tr / step)) + 0.5) * step
    wide, axis = area(times), clock(times)[1] * 10.0 * carry
    grows = (area(times + 1e-6) - area(times - 1e-6)) / 2e-6
    parabola = 1 - (1 - float(flow.wall.gain[cell])) / float(area(np.array([now]))[0])
    low = (flow.shape[0] - 1 - layer[cell]) * 6.0  # the aorta runs down: from the upper face
    at = low + (np.arange(40) + 0.5) / 40 * 6.0 - flow.shape[0] * 3.0 + 3.0 * MIDDLE
    inside, every = [], round(tr / step)
    faces = -flow.shape[0] * 3.0 + 3.0 * MIDDLE, flow.shape[0] * 3.0 + 3.0 * MIDDLE
    for i in range(len(times)):
        at = at - step * parabola * (axis[i] - 2 * grows[i] * at) / wide[i]
        if i % every == every - 1:
            inside.append((at >= faces[0]) & (at <= faces[1]))
    m, e1 = np.ones(40), math.exp(-tr / t1)
    for here in inside[::-1]:
        m = 1 - (1 - np.where(here, m * math.cos(flip), m)) * e1
    return m.mean() / rested(flip_rad=flip, tr_s=tr, t1_s=t1)


#: The waveform holds in the layer above the middle of eight, half a layer off the middle of the slab.
MIDDLE = 1.0


def pulses_of(flow):
    n = len(flow.cells)
    full = lambda v: torch.full((n,), v, dtype=torch.float64)  # noqa: E731
    return {"tr_s": 0.01, "flip_rad": full(math.radians(20.0)), "t1_s": full(1.6)}


@pytest.mark.parametrize("shape", ["pulse", "triphasic"])
def test_the_history_is_that_of_points_carried_along_a_widening_tube(shape):
    layers = stack("cpu", 8, 6.0, 64)
    speeds = {
        "aorta": vf.Vessel(60.0, 15.0, (0, 0, -1), shape, 25.0 if shape == "triphasic" else 0.0)
    }
    kw = {"frames": 16, "speeds": speeds, "heartbeat": BEAT}
    flow = vv.vessel_flow(layers, walls=Walls({"aorta": 0.2}), **kw)
    waves, given = flow.waves_cm_s[0], pulses_of(flow)
    assert next(iter(flow.record["vessels"])) == "aorta"
    clock = lambda t: (t / 0.9 % 1, waves[np.floor(t / 0.9 % 1 * 16).astype(int)], 1.0)  # noqa: E731
    own = ((flow.vessel == 0) & (flow.wall.kind == LUMEN)).nonzero()[:, 0]
    worst, stored = [], []
    for frame in (1, 5, 12):
        got = flow.enhancement(frame, **given)
        still = replace(flow, wall=replace(flow.wall, stored=0 * flow.wall.stored))
        without = still.enhancement(frame, **given)
        for i in own[:: max(1, len(own) // 14)].tolist():
            want = walked(flow, i, (frame + 0.5) / 16 * 0.9, clock, given)
            worst.append(float(got[i]) / want - 1)
            stored.append(float(without[i]) / want - 1)
    rms = [float(np.sqrt(np.mean(np.square(v)))) for v in (worst, stored)]
    print(
        f"{shape}: rms {rms[0]:.4f}, without what the wall stores {rms[1]:.4f}, worst {np.abs(worst).max():.4f}"
    )
    assert rms[0] < 0.01 and np.abs(worst).max() < 0.05 and rms[1] > 2 * rms[0]


def stiff_axis(flow, own, layer):
    """Speed on the axis of each layer over that of the waveform."""
    ratio = (flow.unit[2].abs().double() / flow.wall.gain)[own].numpy()
    return {i: ratio[layer[own.numpy()] == i].mean() for i in np.unique(layer[own.numpy()])}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["tiles", "lines", "turbulence"])
def test_the_closed_form_is_the_engine(case, device):
    layers = stack(device)
    speeds = {
        "aorta": vf.Vessel(30.0, 8.0, (0, 0, -1)),
        "vena_cava": vf.Vessel(9.0, 6.0, (0, 0, 1)),
    }
    kw = {"frames": 4, "speeds": speeds, "heartbeat": Heartbeat(1130.0, 0.2)}
    if case == "turbulence":
        kw |= {"jet": vf.Jet("aorta", 0.3, centre_mm=9.0), "turbulence": Turbulence()}
    flows = [vv.vessel_flow(layers, walls=w, **kw) for w in (None, Walls({"aorta": 0.15}))]
    errors = ScannerErrors(gradient_delay_us=(3.0, 2.0, 1.0)) if case == "lines" else None
    scanner = replace(SCANNER, errors=errors)
    seq = parsed_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, slice_mm=SLAB, tr_ms=300.0,
        te_ms=5.0, flip_deg=40.0, dummies=60,
    )  # fmt: skip
    kw = {
        "matrix": (NZ, N, N),
        "slab_mm": SLAB,
        "noise_seed": None,
        "lines": list(range(0, NZ * N, 7)),
    }
    closed = [scan_volume(seq, layers, scanner, flow=f, **kw).signal for f in flows]
    engine = [
        play_volume(seq, layers, scanner, flow=f, min_amplitude=1e-5, **kw).signal for f in flows
    ]
    change = engine[1] - engine[0]
    error = float((closed[1] - closed[0] - change).norm() / change.norm())
    shows = float(change.norm() / engine[0].norm())
    print(f"walls change {shows:.1e} of the scan; closed against played {error:.1e} of that")
    assert shows > 1e-3 and error < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_the_scan_is_that_of_a_lumen_drawn_wider(device):
    """Blood at rest in a tube of 24 mm that takes up a fifth of its radius, on cells a quarter of a voxel."""
    base = stack(device, NZ, SLAB / NZ, N)
    ends = [[60.0, -60.0, -200.0], [60.0, -60.0, 200.0]]
    seq = parsed_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, slice_mm=SLAB, tr_ms=300.0,
        te_ms=5.0, flip_deg=40.0, dummies=60,
    )  # fmt: skip
    kw = {"matrix": (NZ, N, N), "slab_mm": SLAB, "noise_seed": None, "ideal_spoiling": True}
    image = lambda s: torch.fft.fftshift(  # noqa: E731
        torch.fft.ifftn(
            torch.fft.ifftshift(s.unflatten(1, (NZ, N, N)), dim=(1, 2, 3)), dim=(1, 2, 3)
        ),
        dim=(1, 2, 3),
    )
    narrow, frames = vv.paint_vessels(base, {"a": Path(ends, 24.0)}), 40
    flow = vv.vessel_flow(
        narrow, frames=frames, heartbeat=BEAT, inflow=False, walls=Walls({"a": 0.2}),
        speeds={"a": vf.Vessel(10.0, 10.0, (0, 0, 1))},
    )  # fmt: skip
    flow = replace(flow, frame=11, velocity_phase=False)
    got = scan_volume(seq, narrow, SCANNER, flow=flow, **kw).signal
    before = scan_volume(seq, narrow, SCANNER, **kw).signal
    ratio = math.sqrt(flow.wall.area[list(flow.record["vessels"]).index("a"), 11])
    wide = vv.paint_vessels(base, {"a": Path(ends, 24.0 * ratio)})
    want = scan_volume(seq, wide, SCANNER, **kw).signal
    a, b = image(got - before), image(want - before)
    alike = float((a.conj() * b).sum().abs() / a.norm() / b.norm())
    size = float(a.norm() / b.norm())
    print(f"radius x {ratio:.3f}: alike {alike:.3f}, size {size:.3f}")
    assert ratio > 1.19 and alike > 0.9 and size == pytest.approx(1, abs=0.12)


@pytest.mark.parametrize("device", DEVICES)
def test_a_phase_contrast_cine_with_moving_walls(device):
    layers = stack(device)
    speeds = {"aorta": vf.Vessel(40.0, 10.0, (0, 0, -1))}
    kw = {"frames": 3, "speeds": speeds, "heartbeat": BEAT}
    flow = vv.vessel_flow(layers, walls=Walls(), **kw)
    scan = lambda f: acquire_volume_phase_contrast(  # noqa: E731
        layers, SCANNER, flow=f, matrix=(NZ, N, N), slab_mm=SLAB, venc_cm_s=60.0, tr_ms=300.0,
        te_ms=5.0, flip_deg=40.0, noise_seed=None, axes=("z",), dummies=60,
    )  # fmt: skip
    got = scan(flow)
    assert got.record["velocity_field"]["walls"]["strain"] == {"aorta": 0.062}
    assert not torch.equal(got.kspace, scan(vv.vessel_flow(layers, **kw)).kspace)
    alone = scan(replace(flow, frame=1))
    assert torch.equal(alone.kspace[0], got.kspace[1]), "a phase has the same bits alone"


def _cine(device, venc=300.0, **kw):
    """A scan of blood alone, at rest for the pulses: signal is blood share times velocity phase."""
    layers = vv.paint_vessels(
        stack(device), {"a": Path([[60.0, -60.0, -200.0], [80.0, -60.0, 200.0]], 24.0)}
    )
    blood = layers[0].label_names.index("blood")
    flow = vv.vessel_flow(
        layers, frames=8, heartbeat=BEAT, inflow=False, walls=Walls({"a": 0.2}),
        speeds={"a": vf.Vessel(20.0, 5.0, (0, 0, 1))},
    )  # fmt: skip
    own = flow.vessel == list(flow.record["vessels"]).index("a")
    keep = torch.zeros(math.prod(flow.shape), dtype=torch.bool, device=device)
    keep[flow.cells[own & (flow.wall.kind == LUMEN)]] = True
    keep = keep.view(flow.shape)
    assert all((m.labels[k] == blood).all() for m, k in zip(layers, keep, strict=True))
    layers = [replace(m, pd=torch.where(k, 1.0, 0.0)) for m, k in zip(layers, keep, strict=True)]
    ones = torch.ones((2, NZ, *layers[0].pd.shape), dtype=torch.complex64, device=device)
    scan = acquire_volume_phase_contrast(
        layers, replace(SCANNER, coil_seed=None, coil_maps=ones), flow=flow, matrix=(NZ, N, N),
        slab_mm=SLAB, venc_cm_s=venc, tr_ms=30.0, te_ms=5.0, flip_deg=10.0, noise_seed=None, dummies=600,
        axes=("z",), **kw,
    )  # fmt: skip
    return flow, own, scan


@pytest.mark.parametrize("device", DEVICES)
def test_the_truth_of_every_phase_is_the_blood_that_is_scanned(device):
    flow, own, scan = _cine(device)
    name, cell = list(flow.record["vessels"]).index("a"), (FOV / N) ** 2 * 1e-2
    a = flow.wall.area[name]
    share = scan.blood_fraction
    assert share.shape == (8, NZ, N, N) == scan.vessel_mask.shape == scan.magnitude.shape
    # Only the artery has density, so the magnitude is its blood alone.
    held = scan.magnitude.double().sum((1, 2, 3))
    drawn = float((own & (flow.wall.kind == LUMEN)).sum()) / math.prod(flow.shape) * NZ * N * N
    assert np.allclose(held.cpu().numpy(), drawn * a, rtol=1e-5)
    # The scan: its low spatial frequencies are those of the blood of the phase.
    cut = slice(N // 2 - 5, N // 2 + 6)
    seen = scan.kspace[:, 0, 0, NZ // 2, cut, cut].to(torch.complex128)
    axis = torch.arange(N, device=device).double() - N // 2
    wave = torch.polar(
        torch.ones(N, N, device=device).double(), -2 * math.pi * axis[:, None] * axis / N
    )[cut]
    flat = scan.magnitude.double().sum(1) + 0j
    want = wave @ flat @ wave.mT
    change, truth = seen - seen[-1:], want - want[-1:]
    fit = (truth.conj() * change).sum() / truth.abs().square().sum()
    alike = float((truth.conj() * change).sum().abs() / truth.norm() / change.norm())
    size = float(fit.abs() / ((want.conj() * seen).sum() / want.abs().square().sum()).abs())
    # Volume flow: the phase of the centre of k-space is the mean velocity of all the blood.
    middle = scan.kspace[:, :, 0, NZ // 2, N // 2, N // 2]
    speed = (middle[:, 1] * middle[:, 0].conj()).angle().double() * scan.venc_cm_s / math.pi
    got = (speed * held / NZ * cell).cpu().numpy()
    flows = scan.volume_flow_ml_s[:, name].mean(1).cpu().numpy()
    from_maps = (
        (scan.velocity_cm_s[:, 0].double() * scan.magnitude).sum((1, 2, 3)).cpu().numpy()
        / NZ
        * cell
    )
    print(f"change of the blood: alike {alike:.4f}, size {size:.3f}")
    print("ml/s scanned", got.round(2), "truth", flows.round(2), "maps", from_maps.round(2))
    assert alike > 0.99 and size == pytest.approx(1, abs=0.03)
    assert np.allclose(from_maps, flows, rtol=1e-4) and np.allclose(
        got, flows, atol=0.02 * flows.max()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_the_truth_of_turbulence_and_of_one_phase(device):
    layers = stack(device)
    kw = {
        "frames": 4, "speeds": {"aorta": vf.Vessel(40.0, 10.0, (0, 0, -1))}, "heartbeat": BEAT,
        "jet": vf.Jet("aorta", 0.3, centre_mm=0.0), "turbulence": Turbulence(),
    }  # fmt: skip
    scan = lambda f: acquire_volume_phase_contrast(  # noqa: E731
        layers, SCANNER, flow=f, matrix=(NZ, N, N), slab_mm=SLAB, venc_cm_s=60.0, tr_ms=30.0,
        te_ms=5.0, flip_deg=10.0, noise_seed=None, dummies=600, axes=("x", "z"),
    )  # fmt: skip
    stiff = vv.vessel_flow(layers, **kw)
    names = ("velocity_cm_s", "blood_fraction", "magnitude", "spread_cm_s")
    # Walls that hardly move: the truth of the drawn lumen, now for every phase.
    a, b = scan(stiff), scan(vv.vessel_flow(layers, walls=Walls({"aorta": 1e-7}), **kw))
    for name in names:
        x, y = getattr(a, name), getattr(b, name)
        if name in (
            "velocity_cm_s",
            "spread_cm_s",
        ):  # means over the blood of a voxel, where there is any
            y = y * (a.blood_fraction > 0)
        assert float(x.norm()) > 0
        assert float((x - y).norm()) <= 1e-4 * float(x.norm()), name
    flow = vv.vessel_flow(layers, walls=Walls({"aorta": 0.15}), **kw)
    cine, alone = scan(flow), scan(replace(flow, frame=1))
    for name in (*names, "vessel_mask", "volume_flow_ml_s"):
        assert torch.equal(getattr(cine, name)[1], getattr(alone, name)[0]), name


@pytest.mark.parametrize("device", DEVICES)
def test_the_flow_through_the_layers_is_the_same_to_the_bit_every_time(device):
    """Sums without a fixed order on a GPU moved it by its last digits from call to call."""
    # Many cells in one layer: a vessel that lies nearly in its plane.
    path = Path([[-150.0, -60.0, -12.0], [150.0, -60.0, 12.0]], 9.0)
    layers = vv.paint_vessels(stack(device, 8, 6.0, 256), {"a": path})
    flow = vv.vessel_flow(
        layers, frames=8, speeds={"a": vf.Vessel(60.0, 15.0, (1, 0, 0))}, heartbeat=BEAT,
        walls=Walls({"a": 0.1}),
    )  # fmt: skip
    for frame in range(flow.frames):
        first = flow.through_cm_s(frame)
        assert all(torch.equal(flow.through_cm_s(frame), first) for _ in range(5))


def test_refusals():
    layers = stack()
    kw = {"speeds": {"aorta": vf.Vessel(20.0, 8.0, (0, 0, -1))}, "frames": 4}
    with pytest.raises(ValueError, match="strain must be"):
        Walls({"aorta": 0.5})
    with pytest.raises(ValueError, match="walls of"):
        vv.vessel_flow(layers, heartbeat=BEAT, walls=Walls({"femoral": 0.1}), **kw)
    with pytest.raises(ValueError, match="need a heartbeat"):
        vv.vessel_flow(layers, walls=Walls(), **kw)
    with pytest.raises(ValueError, match="none of"):
        vv.vessel_flow(layers, heartbeat=BEAT, walls=Walls({"aorta": 0.0}), **kw)
    with pytest.raises(TypeError, match="must be a Walls"):
        vv.vessel_flow(layers, heartbeat=BEAT, walls=0.1, **kw)


BEATS = Heartbeat(
    900.0, start=0.3, beats_ms=(900.0, 520.0, 1300.0, 700.0, 900.0, 640.0, 1100.0) * 60, before=2,
    strengths=(1.0, 0.5, 1.0, 1.0, 0.8, 1.0, 1.0) * 60,
)  # fmt: skip


#: The same beats with more of them over when the scan starts.
LATE = replace(BEATS, before=20)


def irregular(flow, times):
    """The state of the walls at real ``times``: the Instants met and which one each has."""
    return instants(times, flow.heartbeat, flow.frames, 0.01)


def test_the_walls_follow_the_real_beats_of_an_irregular_rhythm():
    layers = stack("cpu", 8, 6.0, 64)
    kw = {"frames": 160, "speeds": {"aorta": vf.Vessel(60.0, 15.0, (0, 0, -1))}, "heartbeat": BEATS}
    flow = vv.vessel_flow(layers, walls=Walls({"aorta": 0.2}), **kw)
    row = list(flow.record["vessels"]).index("aorta")
    times = np.arange(6000) * 1e-3
    states, which = irregular(flow, times)
    beat, frame = np.array([(s.beat + BEATS.before, s.frame) for s in states]).T
    area, rate = flow.wall.beats[:, row, beat, frame][:, which]
    # The slope is that of the area in real time, and no beat begins with a jump.
    met = heart_state(times, BEATS, 0.01)
    want = (1 + 0.2 * np.asarray(met.stroke) * distension(met.cycle)[0]) ** 2
    print("area", np.abs(area - want).max(), "paces", sorted({round(s.pace, 2) for s in states}))
    assert np.abs(area - want).max() < 0.012 and np.abs(np.diff(want)).max() < 0.01
    grown = np.cumsum(rate) * 1e-3
    assert np.abs(grown - grown[0] - (want - want[0])).max() < 0.012
    # Blood and tissue share the cells of the rings in every beat, and the blood is the growth.
    lumen = int(((flow.wall.kind == LUMEN) & (flow.vessel == row)).sum())
    taken = flow.taken()
    for i in range(0, len(states), 17):
        blood = taken.wall.share(taken.vessel, states[i])
        tissue = flow.wall.share(flow.vessel, states[i])[flow.wall.kind == TISSUE]
        assert torch.allclose(blood + tissue, torch.ones_like(blood), atol=1e-12)
        own = flow.wall.beats[0, row, beat[i], frame[i]]
        assert float(blood.sum()) == pytest.approx(lumen * (own - 1), rel=1e-9, abs=1e-9)


def test_the_history_follows_walls_of_irregular_beats():
    """Points carried along the widening tube through the real beats, back in time."""
    layers = stack("cpu", 8, 6.0, 64)
    flow = vv.vessel_flow(
        layers, frames=16, heartbeat=LATE, walls=Walls({"aorta": 0.2}),
        speeds={"aorta": vf.Vessel(60.0, 15.0, (0, 0, -1))},
    )  # fmt: skip
    given, seen = pulses_of(flow), []

    def clock(t):
        met = heart_state(t, LATE, 0.01)
        share, stroke = np.asarray(met.cycle) % 1, np.asarray(met.stroke)
        frame = np.floor(share * 16).astype(int)
        return (
            share,
            flow.waves_cm_s[0][frame] * paces(LATE, 16)[met.beat + LATE.before, frame],
            stroke,
        )

    own = ((flow.vessel == 0) & (flow.wall.kind == LUMEN)).nonzero()[:, 0]
    fine = np.arange(0.0, 3.0, 1e-4)
    met = heart_state(fine, LATE, 0.01)
    frames = np.floor(np.asarray(met.cycle) * 16)
    for now in (0.4, 1.3, 2.1):
        inside = irregular(flow, np.array([now]))[0][0]
        same = frames == inside.beat * 16 + inside.frame
        middle = float(fine[same].mean())
        got = flow.enhancement(inside, **given)
        for j in own[:: max(1, len(own) // 10)].tolist():
            seen.append(float(got[j]) / walked(flow, j, middle, clock, given) - 1)
    print("rms", np.sqrt(np.mean(np.square(seen))), "largest", np.abs(seen).max())
    assert np.sqrt(np.mean(np.square(seen))) < 0.01 and np.abs(seen).max() < 0.03


@pytest.mark.parametrize("device", DEVICES)
def test_irregular_beats_in_the_closed_form_and_the_engine(device):
    layers = stack(device)
    seq = parsed_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, slice_mm=SLAB, tr_ms=300.0,
        te_ms=5.0, flip_deg=40.0, dummies=60,
    )  # fmt: skip
    kw = {
        "matrix": (NZ, N, N),
        "slab_mm": SLAB,
        "noise_seed": None,
        "lines": list(range(0, NZ * N, 7)),
    }
    speeds = {"aorta": vf.Vessel(30.0, 8.0, (0, 0, -1))}
    made = lambda h, w: vv.vessel_flow(layers, frames=4, speeds=speeds, heartbeat=h, walls=w)  # noqa: E731
    walls = Walls({"aorta": 0.15})
    flows = [made(BEATS, w) for w in (None, walls)]
    closed = [scan_volume(seq, layers, SCANNER, flow=f, **kw).signal for f in flows]
    engine = [
        play_volume(seq, layers, SCANNER, flow=f, min_amplitude=1e-5, **kw).signal for f in flows
    ]
    change = engine[1] - engine[0]
    error = float((closed[1] - closed[0] - change).norm() / change.norm())
    # A list of regular beats is a regular rhythm.
    alike = [
        scan_volume(seq, layers, SCANNER, flow=made(h, walls), **kw).signal
        for h in (Heartbeat(900.0), Heartbeat(900.0, beats_ms=(900.0,) * 300))
    ]
    same = float((alike[0] - alike[1]).norm() / (closed[1] - closed[0]).norm())
    print(
        f"closed against played {error:.1e}, listed against regular beats {same:.1e} of the change"
    )
    assert error < 1e-3 and same < 1e-3


def test_the_strains_of_the_brain_are_those_of_its_arteries_and_differ_between_patients():
    """Area +2.58 (SD 2.4) % in the middle cerebral artery, +4.20 (2.04) % in normal intracranial arteries."""
    assert (1 + STRAIN["middle_cerebral_left"]) ** 2 == pytest.approx(1.0258)
    assert (1 + STRAIN["circle_of_willis"]) ** 2 == pytest.approx(1.0420)
    assert Walls().strains() == STRAIN and Walls({"aorta": 0.1}, seed=3).strains()["aorta"] == 0.1
    people = [Walls(seed=s).strains() for s in range(2000)]
    assert people[5] == Walls(seed=5).strains() != people[6] and set(people[0]) == set(STRAIN)
    area = {n: np.array([(1 + p[n]) ** 2 - 1 for p in people]) for n in STRAIN}
    assert np.array_equal(area["middle_cerebral_left"], area["middle_cerebral_right"])
    studies = {"middle_cerebral_left": (0.0258, 0.024), "circle_of_willis": (0.042, 0.0204)}
    tops = {"middle_cerebral_left": 0.17, "circle_of_willis": 0.129, "common_carotid": 0.34}
    for name, (mean, sd) in {**studies, "common_carotid": (0.151, 0.051)}.items():
        assert 0.8 * tops[name] < area[name].max() < tops[name]
        assert area[name].mean() == pytest.approx(mean, rel=0.05)
        assert area[name].std() == pytest.approx(sd, rel=0.12) and area[name].min() > 0
    aorta = np.array([p["aorta"] for p in people])
    assert 0.039 <= aorta.min() < 0.04 and 0.086 < aorta.max() <= 0.087
    with pytest.raises(ValueError, match="seed must be a whole number"):
        Walls(seed=1.5)


def test_a_net_holds_the_waveform_where_the_blood_enters_the_slab():
    """The net begins far below the slab: what its wall takes up before the slab is not missing in the slab."""
    layers = stack("cpu", 8, 6.0, 64)
    long = Path([[55.0, -60.0, -160.0], [55.0, -60.0, 60.0]], 14.0)
    layers = paint_nets(layers, {"a": VesselNet({"a": long})})
    speeds = {"a": vf.Vessel(60.0, 15.0, (0, 0, 1))}
    kw = {"frames": 16, "speeds": speeds, "heartbeat": BEAT}
    flow, still = (vv.vessel_flow(layers, walls=w, **kw) for w in (Walls({"a": 0.2}), None))
    first = carried(flow, "a", 2)[0] / carried(still, "a", 2)[0]
    print("flow of the layers over that with fixed walls, start of systole", first.round(3))
    face = 1.5 * first[0] - 0.5 * first[1]  # half a layer before the middle of the first
    assert face == pytest.approx(1.0, abs=0.02) and first[-1] < 0.9


def test_walls_keep_their_heartbeat():
    flow = made("drawn")[1]
    with pytest.raises(ValueError, match="another heartbeat"):
        replace(flow, heartbeat=Heartbeat(1000.0))
