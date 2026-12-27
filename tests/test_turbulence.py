"""Turbulence behind a stenosis: the signal lost against a sum over single spins, the spread against the energy that
was measured, the pressure by hand."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from functools import partial
from itertools import pairwise

import numpy as np
import pytest
from _flow_reference import direct_sum, readouts

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.net_volume import paint_nets
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast import acquire_phase_contrast
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence, write_sequence
from spectramr_io.turbulence import (
    Turbulence,
    Wake,
    axis_loss,
    pressure_drop_mmhg,
    shape_behind,
    spread_loss,
)
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, FOV, SLAB = 32, 4, 320.0, 24.0
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
SPEEDS = {"aorta": vf.Vessel(60.0, 8.0, (0, 0, -1)), "vena_cava": vf.Vessel(9.0, 6.0, (0, 0, 1))}
JET = vf.Jet("aorta", 0.4, centre_mm=9.0, length_mm=36.0)


def stack(device="cpu", slices=NZ, dz=SLAB / NZ):
    maps = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=FOV, slices=slices,
        slice_mm=dz, field_t=3.0, device=device,
    )  # fmt: skip
    return [replace(m, t2_ms=m.t2_ms.clamp(max=20.0)) for m in maps]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["closed", "played"])
def test_the_loss_is_the_sum_over_spins_of_many_velocities(method, device):
    """343 spins to a cell, each with a velocity of its own and no loss, against gradients integrated from the
    text of the file: the moment of every sample counts, that of the readout too."""
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=16, fov_mm=200.0, slices=4,
        slice_mm=6.0, field_t=3.0, device=device,
    )  # fmt: skip
    layers = vv.paint_vessels(layers, {"p": Path([[-60, -30, -20], [60, 20, 20]], 14.0)})
    vessel = {"p": vf.Vessel(40.0, 40.0, (0, 0, 1))}
    flow = vv.vessel_flow(layers, frames=1, profile="plug", speeds=vessel, inflow=False)
    own = torch.zeros(math.prod(flow.shape), device=device)
    own[flow.cells] = 1.0
    layers = [
        replace(m, pd=pd, t2_ms=torch.full_like(m.t2_ms, 20.0), ppm=0 * m.ppm)
        for m, pd in zip(layers, own.view(flow.shape), strict=True)
    ]
    n = len(flow.cells)
    wide = torch.linspace(0.0, 0.8, n, device=device)  # of 40 cm/s, from cell to cell
    kw = {"matrix": (16, 16), "fov_mm": (200.0, 200.0), "slice_mm": 24.0, "partitions": 4}
    kw |= {"tr_ms": 300.0, "te_ms": 6.0, "flip_deg": 40.0, "venc_cm_s": 60.0, "venc_axis": "z"}
    kw |= {"venc_state": "encoded"}
    ones = torch.ones((1, 32, 32), dtype=torch.complex64, device=device)
    scanner = ScannerCondition(3.0, 1, coil_seed=None, coil_maps=ones)
    run = partial(play_volume, min_amplitude=1e-5) if method == "played" else scan_volume
    got = run(
        parsed_sequence("phase_contrast", dummies=60, **kw), layers, scanner,
        flow=replace(flow, spread=wide), matrix=(4, 16, 16), slab_mm=24.0, noise_seed=None,
    ).signal.cpu().numpy().ravel()  # fmt: skip
    k, m1, t = readouts(write_sequence("phase_contrast", dummies=0, **kw))
    layer, row, col = np.unravel_index(flow.cells.cpu().numpy(), flow.shape)
    y, x = (v.cpu().numpy() for v in vf._positions(layers[0]))
    where = np.stack([x[row, col], y[row, col], (layer - 2) * 6.0]) * 1e-3
    v, sigma = flow.velocity(0).cpu().numpy() * 1e-2, wide.cpu().numpy() * 0.4
    node, weight = np.polynomial.hermite_e.hermegauss(7)
    weight = weight / weight.sum()
    want = 0.0
    for (i, a), (j, b), (h, c) in itertools.product(enumerate(node), repeat=3):
        u = np.array([a, b, c])[:, None] * sigma
        want = want + weight[i] * weight[j] * weight[h] * direct_sum(k, m1, where, v + u, 1.0)
    fade = np.exp(-t / 0.02) * np.sinc(k[..., 2] * 6e-3)
    want, calm = (want * fade).ravel(), (direct_sum(k, m1, where, v, 1.0) * fade).ravel()
    # The moment at the middle of each readout for all its samples.
    flat = np.repeat(m1[:, 8:9], 16, 1)
    left = np.exp(-2 * math.pi**2 * (flat**2).sum(-1)[..., None] * sigma**2)
    middle = ((np.exp(-2j * math.pi * (k @ where + m1 @ v)) * left).sum(-1) * fade).ravel()
    scale = np.vdot(want, got) / np.vdot(want, want)
    off = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)  # noqa: E731
    print(
        f"{n} cells: {off(got, scale * want):.1e}; calm {off(calm, want):.2f}, middle {off(middle, want):.1e}"
    )
    assert abs(np.angle(scale)) < 1e-3 and off(got, scale * want) < 4e-4
    assert off(calm, want) > 0.2 and off(middle, want) > 2e-3, "the test can see both"


def test_the_loss_of_a_voxel_is_that_of_many_random_spins():
    rng, sigma = np.random.default_rng(3), 0.15
    moment = np.array([0.4, -0.7, 1.1])
    v = np.array([0.5, 0.2, -0.3]) + sigma * rng.standard_normal((400_000, 3))
    signal = np.exp(-2j * math.pi * v @ moment).mean()
    want = float(spread_loss(torch.tensor([sigma]), moment)[0])
    assert abs(signal) == pytest.approx(want, abs=4e-3) and 0.2 < want < 0.6
    turned = np.angle(signal * np.exp(2j * math.pi * np.array([0.5, 0.2, -0.3]) @ moment))
    assert abs(turned) < 0.01, "the mean phase is kept"
    each = [axis_loss(torch.tensor([sigma]), torch.tensor([m])) for m in moment]
    assert float(math.prod(each)) == pytest.approx(want, rel=1e-6)
    # venc: a spread of venc / pi leaves exp(-1/2), as the encoding is 1 / (2 venc).
    venc = 1.5
    assert float(axis_loss(torch.tensor([venc / math.pi]), torch.tensor([0.5 / venc]))) == (
        pytest.approx(math.exp(-0.5), rel=1e-6)
    )


@pytest.mark.parametrize(("flow_ml_s", "energy"), [(10.0, 2.03e-5), (20.0, 9.36e-5)])
def test_the_energy_behind_a_throat_is_the_one_that_was_measured(flow_ml_s, energy):
    """A pipe of 14.6 mm with 75 % of its area closed, water, six diameters (doi:10.1002/mrm.25698)."""
    diameter, area = 14.6e-3, math.pi / 4 * 14.6e-3**2
    x = torch.linspace(0, 6, 6001, dtype=torch.float64)[1:]
    sigma = Turbulence().intensity * flow_ml_s * 1e-6 / (area / 4) * shape_behind(x)
    got = 1000 / 2 * 3 * float((sigma**2).mean()) * 6 * diameter * area
    print(f"{got:.2e} J against {energy:.2e}")
    assert got == pytest.approx(energy, rel=0.12)
    high = x[sigma.argmax()]
    assert 3 < high < 6 and not shape_behind(torch.tensor([-1.0, 0.0, 15.0])).any()


def test_the_pressure_drop_is_four_times_the_square_of_the_speed():
    wake = Wake("a", None, None, 20.0, 0.5, 1.0, 0.5)
    # 1 m/s before a throat of a quarter of the area: 4 m/s, 4 * (16 - 1) mmHg.
    assert pressure_drop_mmhg(wake, np.array([100.0, 0.0, -30.0])) == pytest.approx(
        [59.6, 0.0, 0.0], abs=0.05
    )


@pytest.mark.parametrize("device", DEVICES)
def test_the_spread_lies_behind_the_throat_and_follows_the_beat(device):
    layers = stack(device, slices=8, dz=6.0)
    kw = {"frames": 4, "speeds": SPEEDS, "jet": JET, "heartbeat": Heartbeat(900.0)}
    plain = vv.vessel_flow(layers, **kw)
    flow = vv.vessel_flow(layers, turbulence=Turbulence(), **kw)
    n = len(plain.cells)
    for name in ("cells", "unit", "vessel", "travel_mm"):
        a, b = getattr(plain, name), getattr(flow, name)
        assert torch.equal(a, b[..., :n]), name
    assert len(flow.cells) > n and not flow.unit[:, n:].any() and (flow.spread[n:] > 0).all()
    blood = torch.stack([m.labels == m.label_names.index("blood") for m in layers]).flatten()
    assert blood[flow.cells].all() and flow.record["turbulence"] == {
        "intensity": 0.13,
        "onset": 400.0,
    }
    # The aorta runs down: the wake is below the throat at z = 9 mm.
    z = vv._heights(layers)[(flow.cells // (4 * N * N)).cpu().numpy()]
    wide = flow.spread.cpu().numpy() > 0
    own = flow.vessel.cpu().numpy() == list(flow.record["vessels"]).index("aorta")
    assert wide.any() and (z[wide] < 9.0).all() and own[wide].all() and wide[own & (z < 9.0)].all()
    # One value across the lumen, by the formula with the diameter of the drawn aorta.
    at = -(z[wide] - 9.0)
    for depth in np.unique(at):
        assert np.ptp(flow.spread.cpu().numpy()[wide][at == depth]) < 1e-6
    fast = [float(flow.spread_cm_s(f).max()) for f in range(4)]
    speed = flow.waves_cm_s[list(flow.record["vessels"]).index("aorta")]
    onset = flow.onset_cm_s[list(flow.record["vessels"]).index("aorta")]
    assert 3 < onset < 40, "a Reynolds number of 400"
    for f, w in zip(fast, speed, strict=True):
        assert (f == 0) == (w <= onset)
        assert f == 0 or f / w == pytest.approx(max(fast) / max(speed), rel=1e-6)
    drop = flow.record["pressure_drop_mmhg"]["aorta"]
    v = max(speed) / 100
    assert max(drop) == pytest.approx(1060 / 2 * v**2 * (0.6**-4 - 1) / 133.322, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_a_stenosis_of_a_net_and_of_a_path_have_the_same_wake(device):
    """A straight vessel as a net with a lumen that is truly narrow, and as a painted path."""

    layers = stack(device, slices=8, dz=6.0)
    points, jet = [[60.0, -60.0, -200.0], [60.0, -60.0, 200.0]], vf.Jet("a", 0.4, None, 188.0, 20.0)
    bare = {"speeds": {"a": vf.Vessel(60.0, 20.0, (0, 0, 1))}, "frames": 2}
    path = vv.paint_vessels(layers, {"a": Path(points, 18.0)})
    net = paint_nets(layers, {"a": VesselNet({"a": Path(points, 18.0)}, jets=(jet,))})
    one = vv.vessel_flow(path, jet=jet, turbulence=Turbulence(), **bare)
    two = vv.vessel_flow(net, turbulence=Turbulence(), **bare)
    means = []
    for f, name in ((one, "a"), (two, "a.a")):
        layer = f.cells // (4 * N * N)
        own = f.vessel == list(f.record["vessels"]).index("a")
        s = f.spread_cm_s(0)
        means.append([float(s[own & (layer == i)].max()) for i in range(8)])
        assert max(f.record["pressure_drop_mmhg"][name]) > 0
    assert means[0][0] == 0 and means[0][7] > 1
    assert means[1] == pytest.approx(means[0], rel=0.03, abs=0.05)
    at = lambda f: next(iter(f.record["pressure_drop_mmhg"].values()))  # noqa: E731
    assert at(two) == pytest.approx(at(one), rel=0.02)
    lumen = lambda maps: [int((m.labels == m.label_names.index("blood")).sum()) for m in maps]  # noqa: E731
    assert min(np.subtract(lumen(path), lumen(net))) >= 0 and lumen(net)[3] < lumen(path)[3]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("back", [False, True])
def test_the_wake_goes_on_into_the_branches(back, device):
    """A throat 20 mm before a fork: the spread is that of a straight tube at the same way, in both daughters; a
    vessel that only joins the flow has none before the joint."""
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=96, fov_mm=220.0, slices=20,
        slice_mm=3.0, field_t=3.0, device=device,
    )  # fmt: skip
    ends = (
        [[0.0, 0.0, -45.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [22.0, 0.0, 45.0]],
        [[0.0, 0.0, 0.0], [-22.0, 0.0, 45.0]],
    )
    if back:  # drawn against the blood: two vessels join and leave by the stem
        ends = [p[::-1] for p in ends]
    parts = {
        n: Path(p, r)
        for n, p, r in zip(("stem", "left", "right"), ends, (8.0, 6.5, 6.5), strict=True)
    }
    jets = (
        (vf.Jet("left", 0.4, centre_mm=20.0, length_mm=16.0),)
        if back
        else (vf.Jet("stem", 0.4, centre_mm=25.0, length_mm=16.0),)
    )
    layers = paint_nets(layers, {"n": VesselNet(parts, jets=jets)})
    speeds = {"n": vf.Vessel(100.0, 100.0, (0, 0, 1))}
    flow = vv.vessel_flow(layers, frames=1, speeds=speeds, turbulence=Turbulence(0.3))
    size = math.prod(flow.shape[1:])
    z = ((flow.cells // size).cpu().numpy() - 10) * 3.0
    x = vf._positions(layers[0])[1].flatten()[flow.cells % size].cpu().numpy()
    spread = flow.spread_cm_s(0).cpu().numpy()
    top = lambda at: float(spread[at].max()) if at.any() else 0.0  # noqa: E731
    if back:
        assert top((x < -8) & (z > 10)) == 0.0 and top((x > 8) & (z > 30)) == 0.0
        assert top(z < -12) > 0.5 * top((x > 0) & (z > 0) & (z < 20)) > 0
        return
    wide = flow.spread.cpu().numpy() / float(flow.spread.max())
    for side in (x > 0, x < 0):
        for height in (12.0, 24.0):
            here = side & (z == height)
            way = 20.0 + math.hypot(height, height * 22 / 45)
            want = shape_behind(torch.tensor([way / 16.0, 4.0], dtype=torch.float64))
            print(height, wide[here].mean(), float(want[0] / want[1]))
            assert wide[here].mean() == pytest.approx(float(want[0] / want[1]), abs=0.06)
    near = [top(z == h) for h in (-6.0, -3.0, 0.0, 3.0, 6.0)]
    assert max(b / a for a, b in pairwise(near)) < 1.35, "no jump at the fork"


@pytest.mark.parametrize("device", DEVICES)
def test_a_slice_across_a_wake_loses_the_signal_of_the_formula(device):
    """The signal of the blood of a slice over that without turbulence, from the images."""
    points = [[60.0, -60.0, -200.0], [60.0, -60.0, 200.0]]
    maps = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=FOV, slices=1,
        slice_mm=6.0, field_t=3.0, device=device,
    )[0]  # fmt: skip
    (maps,) = vv.paint_vessels([maps], {"a": Path(points, 30.0)})
    kw = {
        "frames": 1, "speeds": {"a": vf.Vessel(40.0, 40.0, (0, 0, 1))}, "inflow": False,
        "jet": vf.Jet("a", 0.3, centre_mm=40.0, length_mm=40.0),
    }  # fmt: skip
    scan = lambda f: acquire_phase_contrast(  # noqa: E731
        replace(maps, flow=f), SCANNER, matrix=(N, N), venc_cm_s=20.0, tr_ms=300.0, te_ms=5.0,
        flip_deg=40.0, noise_seed=None, axes=("z",),
    )  # fmt: skip
    # Behind the throat, 160 mm of 60 mm diameters away.
    calm = scan(vf.vessel_velocity(maps, **kw))
    wild = scan(vf.vessel_velocity(maps, turbulence=Turbulence(), **kw))
    assert calm.spread_cm_s is None and wild.record["velocity_field"]["turbulence"]
    image = lambda s: torch.fft.fftshift(  # noqa: E731
        torch.fft.ifft2(torch.fft.ifftshift(s.kspace, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )[0]
    inside = wild.blood_fraction > 0.99
    inside &= torch.nn.functional.avg_pool2d(inside[None, None].float(), 3, 1, 1)[0, 0] > 0.99
    assert int(inside.sum()) >= 5
    ratio = (image(wild).abs().sum(1) / image(calm).abs().sum(1))[:, inside].mean(1).tolist()
    sigma = float(wild.spread_cm_s[0][inside].mean()) * 1e-2
    moment = np.array(wild.record["first_moments_cycles_s_per_m"])
    want = [math.exp(-2 * math.pi**2 * sigma**2 * float(m @ m)) for m in moment]
    print("sigma", sigma, "signal", ratio, "formula", want)
    assert sigma > 0.05 and want[1] < 0.7 and ratio == pytest.approx(want, abs=0.02)


def test_refusals():
    for bad in ({"intensity": 0.0}, {"intensity": 2.0}, {"onset": -1.0}, {"onset": math.inf}):
        with pytest.raises(ValueError, match="Turbulence"):
            Turbulence(**bad)
    layers = stack()
    with pytest.raises(ValueError, match="behind a stenosis, and there is none"):
        vv.vessel_flow(layers, speeds=SPEEDS, turbulence=Turbulence())
    with pytest.raises(TypeError, match="must be a Turbulence"):
        vv.vessel_flow(layers, speeds=SPEEDS, jet=JET, turbulence=0.2)
    jet = vf.Jet("aorta", 0.4)
    with pytest.raises(ValueError, match="at the throat"):
        vf.vessel_velocity(layers[0], jet=jet, turbulence=Turbulence())
    flow = vv.vessel_flow(layers, speeds=SPEEDS, jet=JET, turbulence=Turbulence())
    with pytest.raises(ValueError, match="malformed"):
        replace(flow, spread=-flow.spread - 1)
    with pytest.raises(ValueError, match="onset_cm_s"):
        replace(flow, onset_cm_s=[1.0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("delay", [False, True])
def test_the_closed_form_of_a_beating_wake_is_the_engine(device, delay):
    """Four frames of a beat within one scan; with a gradient delay the sum goes line by line."""
    layers = stack(device)
    kw = {"frames": 4, "speeds": SPEEDS, "jet": JET, "heartbeat": Heartbeat(1130.0, 0.2)}
    flows = [vv.vessel_flow(layers, turbulence=t, **kw) for t in (None, Turbulence())]
    errors = ScannerErrors(gradient_delay_us=(3.0, 2.0, 1.0)) if delay else None
    scanner = replace(SCANNER, errors=errors)
    seq = parsed_sequence(
        "phase_contrast", matrix=(N, N), fov_mm=(FOV, FOV), partitions=NZ, slice_mm=SLAB, tr_ms=300.0,
        te_ms=6.0, flip_deg=40.0, dummies=60, venc_cm_s=40.0, venc_axis="z", venc_state="encoded",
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
    shows = float((engine[1] - engine[0]).norm() / engine[0].norm())
    error = float(
        ((closed[1] - closed[0]) - (engine[1] - engine[0])).norm() / (engine[1] - engine[0]).norm()
    )
    print(f"turbulence changes {shows:.1e} of the scan; closed against played {error:.1e} of that")
    assert shows > 1e-3 and error < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_a_phase_contrast_volume_with_turbulence(device):
    layers = stack(device)
    kw = {"frames": 3, "speeds": SPEEDS, "jet": JET, "heartbeat": Heartbeat(900.0)}
    scan = lambda f: acquire_volume_phase_contrast(  # noqa: E731
        layers, SCANNER, flow=f, matrix=(NZ, N, N), slab_mm=SLAB, venc_cm_s=60.0, tr_ms=300.0,
        te_ms=5.0, flip_deg=40.0, noise_seed=None, axes=("z",), dummies=60,
    )  # fmt: skip
    flow = vv.vessel_flow(layers, turbulence=Turbulence(), **kw)
    calm, wild = scan(vv.vessel_flow(layers, **kw)), scan(flow)
    assert calm.spread_cm_s is None and wild.spread_cm_s.shape == (3, NZ, N, N)
    assert torch.equal(calm.velocity_cm_s, wild.velocity_cm_s)
    assert wild.record["velocity_field"]["pressure_drop_mmhg"]["aorta"]
    change = (wild.kspace - calm.kspace).flatten(2).norm(dim=2)
    strong = [float(flow.spread_cm_s(f).max()) for f in range(3)]
    for f in range(3):
        assert (strong[f] > 0) == bool(wild.spread_cm_s[f].any()) == bool(change[f].max() > 1e-5)
    assert max(strong) > 0 and change[:, 1].max() > 2 * change[:, 0].max()
    # A phase has the same bits alone and among the others.
    alone = scan(replace(flow, frame=1))
    assert torch.equal(alone.kspace[0], wild.kspace[1])
