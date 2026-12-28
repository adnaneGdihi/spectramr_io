"""Muscle that the shortening of the ventricle moves through the slice of a cine (``wall_history``)."""

import math

import numpy as np
import pytest
import torch
from spectramr_io import patient_motion as pm
from spectramr_io.chamber_flow import muscle
from spectramr_io.heart_function import HeartFunction
from spectramr_io.heart_rhythm import contraction
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.scanner_twin import ScannerCondition
from test_cine_inflow import HEART, TR, cine, painter, sequence
from test_scanner_closed import devices

WHOLE = ScannerCondition(1.5, 1, coil_seed=None)
SHOWN = {"mode": "retrospective", "views": 6, "acceleration": 1}


def ssfp(flip=60.0):
    return sequence("balanced_ssfp", flip_deg=flip)


def walls(seq, device="cpu", **kw):
    return cine(seq, device, **({"inflow": False, "wall_history": True} | kw))


def column(t1, t2, flip, shares, high, short, off_hz, laps=14):
    """Muscle as points 0.02 mm apart over an apex at rest, ``high`` mm under the middle of a slice of 8 mm: their signal per
    length of the slice over that at rest, at the ``shares`` of the beat. Written apart from the library."""
    n = round(0.9 / TR)
    # The length is one over a line in the contraction.
    length = 1 / (1 + (1 / (1 - short) - 1) * np.asarray(contraction(np.arange(n) / n)))
    z0 = np.arange(high - 12, high + 24, 0.02)
    turn, seen = -np.exp(-2j * np.pi * off_hz * TR), {}
    for size in (length, np.ones(n)):
        xy, z, sums = np.zeros(len(z0), complex), np.ones(len(z0)), []
        for p in range(laps * n):
            inside = np.abs(z0 * size[p % n] - high) < 4
            xy, z = turn * xy * math.exp(-TR / t2), 1 + (z - 1) * math.exp(-TR / t1)
            c, s = np.cos(flip * inside), np.sin(flip * inside)
            xy, z = c * xy.real + s * z + 1j * xy.imag, c * z - s * xy.real
            sums.append(abs(xy[inside].sum()) * size[p % n])
        seen[size is length] = np.asarray(sums[-n:])
    at = np.round(np.asarray(shares) * n).astype(int) % n
    return (seen[True] / seen[False])[at]


@pytest.mark.parametrize(("flip", "off_hz"), [(60.0, 0.0), (23.0, 0.0), (60.0, 55.0), (23.0, 55.0)])
def test_muscle_is_that_of_an_independent_recursion(flip, off_hz):
    scanner = ScannerCondition(1.5, 1, coil_seed=None, b0_hz=off_hz)
    scan = walls(ssfp(flip), scanner=scanner, heart=pm.Heartbeat(900.0), **SHOWN)
    rest, full = painter()([(0.0, 0.0), (0.0, 1.0)])
    on = rest.labels == rest.label_names.index("myocardium")
    t1, t2 = (float(v[on][0]) * 1e-3 for v in (rest.t1_ms, rest.t2_ms))
    length, end = (m.record["heart"]["now"]["half_lengths_mm"] for m in (rest, full))
    high = length[1] + rest.record["slice_z_mm"] - rest.record["lv_centre_mm"][2]
    shares = (np.arange(12) + 0.5) / 12
    want = column(t1, t2, np.radians(flip), shares, high, 1 - end[0] / length[0], off_hz)
    np.testing.assert_allclose(scan.record["wall_gain"], want, rtol=0.03)
    assert want.max() > 1.2


def test_muscle_keeps_its_volume_over_an_apex_at_rest():
    rest, full = painter()([(0.0, 0.0), (0.0, 1.0)])
    wall = muscle(rest, full, 1.0)
    length, end = (m.record["heart"]["now"]["half_lengths_mm"][0] for m in (rest, full))
    apex = wall.z[0]
    layer = np.interp(40.0, wall.z - apex, wall.below[0])
    assert np.interp(layer, wall.below[-1], wall.z - apex) == pytest.approx(40.0 * end / length)
    assert (wall.total([0.5, 1.0]) >= wall.total([0.0])).all()  # nothing leaves


@pytest.mark.parametrize("kind", ["ssfp", "spoiled"])
def test_a_wall_that_does_not_move_changes_nothing(kind):
    seq = ssfp() if kind == "ssfp" else sequence("gradient_echo", flip_deg=20.0, te_ms=2.0)
    still = PatientSpec("heart", "healthy", 3, heart=HeartFunction())
    render = painter(spec=still)

    def at_rest(phases):
        return render([(b, 0.0) for b, _ in phases])

    from spectramr_io.cine import acquire_cine

    on, off = (
        acquire_cine(
            seq, at_rest, WHOLE, pm.Physiology(None, HEART), matrix=(48, 48), frames=3,
            acceleration=4, noise_seed=None, wall_history=v,
        )
        for v in (True, False)
    )  # fmt: skip
    np.testing.assert_allclose(on.record["wall_gain"], 1.0, atol=2e-3)
    assert (on.kspace - off.kspace).norm() < 1e-3 * off.kspace.norm()


def test_only_the_wall_changes_and_only_when_asked():
    on, off = (walls(ssfp(), wall_history=v, scanner=WHOLE, **SHOWN) for v in (True, False))
    assert off.record["wall_gain"] is None and off.record["wall_history"] is False
    assert on.record["inflow_gain"] is None and on.record["inflow"] is None
    change = torch.fft.fftshift(
        torch.fft.ifft2((on.true_kspace() - off.true_kspace())[:, 0]), dim=(-2, -1)
    ).abs()
    for frame, at in zip(change, on.truth, strict=True):
        maps = on.maps[at]
        wall = maps.labels == maps.label_names.index("myocardium")
        fine = wall.float()[None, None]
        near = torch.nn.functional.adaptive_max_pool2d(fine, 48)[0, 0]
        near = torch.nn.functional.max_pool2d(near[None, None], 5, 1, 2)[0, 0] > 0
        assert frame[~near].square().sum() < 0.05 * frame.square().sum()


def test_blood_and_muscle_go_together():
    both, wall, blood = (
        cine(ssfp(), inflow=i, wall_history=w)
        for i, w in ((True, True), (False, True), (True, False))
    )
    np.testing.assert_allclose(both.record["wall_gain"], wall.record["wall_gain"], rtol=0.01)
    np.testing.assert_allclose(both.record["inflow_gain"], blood.record["inflow_gain"], rtol=0.01)
    off = cine(ssfp(), inflow=False)
    sum_of = wall.kspace + blood.kspace - off.kspace
    assert (both.kspace - sum_of).norm() < 0.02 * (both.kspace - off.kspace).norm()


def test_blood_and_muscle_are_followed_each_in_its_own_chambers(monkeypatch):
    from spectramr_io import cine_inflow

    seen, over_rest = [], cine_inflow.over_rest
    monkeypatch.setattr(
        cine_inflow,
        "over_rest",
        lambda tracks, *a, **k: seen.append((len(tracks), k["e1"])) or over_rest(tracks, *a, **k),
    )
    cine(ssfp(), wall_history=True)
    # Ventricles and wall, each with the one T1 of its tissue.
    assert [many for many, _ in seen] == [2, 1]
    assert all(len(torch.unique(e1)) == 1 for _, e1 in seen)
    assert seen[0][1][0] != seen[1][1][0]


@pytest.mark.parametrize("stage", ["acute", "chronic"])
def test_every_tissue_of_the_wall_has_its_own_relaxation(stage, monkeypatch):
    from spectramr_io import cine_inflow

    seen, over_rest = [], cine_inflow.over_rest
    monkeypatch.setattr(
        cine_inflow, "over_rest", lambda *a, **k: seen.append(k["e1"]) or over_rest(*a, **k)
    )
    spec = PatientSpec("heart", "infarct", 1, stage=stage, heart=HeartFunction())
    from spectramr_io.cine import acquire_cine

    seq = sequence("balanced_ssfp", flip_deg=60.0, matrix=(96, 96))
    scan = acquire_cine(
        seq, painter(spec=spec, matrix=96), WHOLE, pm.Physiology(None, HEART), matrix=(96, 96),
        frames=2, acceleration=8, noise_seed=None, wall_history=True,
    )  # fmt: skip
    maps = scan.maps[0]
    held = [n for n in ("myocardium", "infarct", "infarct_oedema")
            if (maps.labels == maps.label_names.index(n)).any()]  # fmt: skip
    t1 = {float(maps.t1_ms[maps.labels == maps.label_names.index(n)][0]) for n in held}
    want = torch.exp(-1e3 * TR / torch.tensor(sorted(t1), dtype=torch.float64))
    assert len(t1) > 1
    torch.testing.assert_close(torch.unique(seen[0]), want, rtol=1e-7, atol=0)


def test_both_methods_have_the_same_muscle():
    steady, stepped = (walls(ssfp(), method=m) for m in ("steady", "stepped"))
    off = walls(ssfp(), wall_history=False)
    size = (steady.kspace - off.kspace).norm()
    assert (steady.kspace - stepped.kspace).norm() < 0.05 * size


def test_an_rf_spoiled_cine_takes_it():
    seq = sequence("gradient_echo", flip_deg=20.0, te_ms=2.0)
    regular = walls(seq)
    beats = pm.Heartbeat(900.0, 0.1, beats_ms=(900.0,) * 4, before=1)
    listed = walls(seq, heart=beats)
    size = (regular.kspace - walls(seq, wall_history=False).kspace).norm()
    assert size > 0 and (regular.kspace - listed.kspace).norm() < 5e-3 * size


def test_what_it_does_not_have_is_refused():
    with pytest.raises(ValueError, match="wall_history: a heart that does not beat"):
        walls(ssfp(), heart=None)
    with pytest.raises(ValueError, match="wall_history: .*HeartFunction"):
        walls(ssfp(), spec=PatientSpec("heart", "healthy", 3))
    with pytest.raises(ValueError, match="start_up: the wall_history"):
        walls(ssfp(), start_up=True)


@pytest.mark.skipif("cuda" not in map(str, devices()), reason="needs a CUDA device")
@pytest.mark.parametrize("family", ["balanced_ssfp", "gradient_echo"])
def test_cuda_has_the_muscle_of_the_cpu(family):
    more = {} if family == "balanced_ssfp" else {"te_ms": 2.0}
    seq = sequence(family, flip_deg=30.0, **more)
    host, card = (walls(seq, d, breathing=pm.Breathing(4.0, 0.2)) for d in ("cpu", "cuda"))
    size = (
        host.kspace - walls(seq, wall_history=False, breathing=pm.Breathing(4.0, 0.2)).kspace
    ).norm()
    assert (host.kspace - card.kspace.cpu()).norm() < 0.02 * size
    np.testing.assert_allclose(card.record["wall_gain"], host.record["wall_gain"], rtol=2e-3)
