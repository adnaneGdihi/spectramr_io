"""A velocity per cell against direct summation, and the vessel generator."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from _flow_reference import readouts

torch = pytest.importorskip("torch")

from spectramr_io import gpu, velocity_field
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io.blood_flow import BloodFlow
from spectramr_io.flow_moments import echo_moments, readout_gains
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.sequence_library import write_sequence
from spectramr_io.velocity_field import VelocityField, moment_nodes, sample_weights
from spectramr_io.volume_flow import instants

N, FOV = 32, 320.0
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 1, coil_seed=None, snr0=50.0)


def sequence(**kw):
    args = {"tr_ms": 20.0, "te_ms": 6.0, "flip_deg": 20.0, "dummies": 100} | kw
    text = write_sequence("gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, **args)
    return read_pulseq(text.encode())


def patient(anatomy="abdomen", device="cpu"):
    spec = pt.PatientSpec(anatomy, "healthy", 1, tissue_cv=0.0)
    return pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0, device=device)


def played(seq, maps, **kw):
    return play(seq, maps, SCANNER, matrix=(N, N), noise_seed=None, **kw)


def test_the_interpolation_of_the_moments_is_the_phase_factor():
    rng = np.random.default_rng(0)
    m = np.stack([np.full(64, 0.3), np.linspace(-0.2, 0.25, 64), rng.uniform(-0.1, 0.1, 64)], 1)
    vmax = np.array([1.5, 1.0, 0.8])
    nodes, weights = moment_nodes(m, vmax)
    v = rng.uniform(-1, 1, (200, 3)) * vmax
    exact = np.exp(-2j * np.pi * v @ m.T)
    got = np.exp(-2j * np.pi * v @ nodes.T) @ weights.T
    assert np.abs(got - exact).max() < 1e-5


def test_blood_that_does_not_move_along_the_readout_is_played_as_before():
    """The nodes and weights are those of the middle samples, one row for each readout."""
    seq, vmax = sequence(), np.array([0.0, 0.7, 1.2])
    moments, gains = echo_moments(seq, 3.0)[0], readout_gains(seq, 3.0)
    chosen = np.arange(3, N)
    taken, nodes, weights = sample_weights(moments, gains, chosen, vmax)
    want = moment_nodes(moments[chosen], vmax)
    assert taken is chosen and np.array_equal(nodes, want[0]) and np.array_equal(weights, want[1])
    taken, _, weights = sample_weights(moments, gains, chosen, vmax + 0.1)
    assert taken.dtype == bool and taken.sum() == len(weights) == N * len(chosen)


@pytest.mark.parametrize("device", DEVICES)
def test_the_moving_cells_are_the_direct_sum(device):
    """Identical tissue everywhere: the signal is one constant times the sum over the cells, with
    the velocity phase of each, and the constant comes from the object at rest."""
    seq = sequence(dummies=300)
    base = patient(device=device)
    h, w = base.pd.shape
    keep = torch.zeros((h, w), dtype=torch.bool, device=base.pd.device)
    keep[20:30, 22:36] = True
    fill = lambda v, like: torch.where(keep, torch.full_like(like, v), torch.zeros_like(like))  # noqa: E731
    maps = replace(
        base, pd=fill(1.0, base.pd), t1_ms=torch.full_like(base.pd, 800.0),
        t2_ms=torch.full_like(base.pd, 4.0), ppm=torch.zeros_like(base.pd),
    )  # fmt: skip
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    v = torch.stack([(xx - 28) * 4.0, (yy - 25) * -6.0, (xx - yy) * 1.5]).float()
    v = torch.where(keep, v.to(base.pd.device), torch.zeros(3, h, w, device=base.pd.device))
    still = played(seq, maps)
    got = played(seq, replace(maps, flow=VelocityField(v, inflow=False)))
    # Gradients integrated from the text of the file, with the moment of every sample.
    text = write_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=8.0, tr_ms=20.0, te_ms=6.0,
        flip_deg=20.0, dummies=0,
    )  # fmt: skip
    moments = readouts(text)[1].reshape(-1, 3)
    cell = FOV / N / maps.oversample
    at = lambda i: -(N // 2 + 0.5) * FOV / N + (i + 0.5) * cell  # noqa: E731
    cy, cx = np.nonzero(keep.cpu().numpy())
    r = np.stack([at(cx), at(cy), np.zeros(len(cx))], 1) * 1e-3
    vel = v.cpu().numpy()[:, cy, cx].T.astype(np.float64) * 1e-2
    k = np.asarray(still.k)
    # T2 decays during the readout; all cells alike, so it is one factor per sample.
    rest = np.exp(-2j * np.pi * k @ r.T - np.asarray(still.t_s)[:, None] / 0.004)
    moving = rest * np.exp(-2j * np.pi * (moments @ vel.T))
    static = still.signal.cpu().numpy()[0]
    scale = np.vdot(rest.sum(1), static) / np.vdot(rest.sum(1), rest.sum(1))
    top = np.abs(static).max()
    assert np.abs(static - scale * rest.sum(1)).max() < 2e-3 * top
    assert np.abs(got.signal.cpu().numpy()[0] - scale * moving.sum(1)).max() < 3e-3 * top
    assert np.abs(got.signal.cpu().numpy()[0] - static).max() > 0.05 * top, "the flow shows"


def test_a_uniform_field_is_the_scalar_plug_flow():
    """One velocity for all blood: phase and inflow of ``BloodFlow`` and of the field agree."""
    seq, maps = sequence(), patient()
    blood = maps.labels == maps.label_names.index("blood")
    v = torch.zeros((3, *maps.pd.shape))
    v[2][blood] = 40.0
    scalar = BloodFlow(40.0, 40.0, profile="plug")
    want = played(seq, replace(maps, flow=scalar)).signal
    got = played(seq, replace(maps, flow=VelocityField(v))).signal
    still = played(seq, maps).signal
    top = float((want - still).abs().max())
    assert top > 0
    assert float((got - want).abs().max()) < 1e-3 * top


def test_a_field_of_rest_and_flow_off_are_bit_identical():
    seq, maps = sequence(), patient()
    still = played(seq, maps)
    zero = VelocityField(torch.zeros((3, *maps.pd.shape)))
    assert torch.equal(played(seq, replace(maps, flow=zero)).signal, still.signal)


def test_many_factors_go_through_more_than_one_play_with_the_same_result(monkeypatch):
    seq, maps = sequence(dummies=10), patient()
    v = torch.zeros((2, 3, *maps.pd.shape))
    v[0, 1, 20:30, 22:36], v[1, 0, 20:30, 22:36] = 60.0, -80.0
    maps = replace(maps, flow=VelocityField(v, heartbeat=Heartbeat(900.0)))
    want = played(seq, maps).signal
    for sets in (1, 3):
        monkeypatch.setattr(velocity_field, "_SETS", sets)
        assert torch.equal(played(seq, maps).signal, want), sets
    with pytest.raises(ValueError, match="share one"):
        flows = [maps.flow, VelocityField(v.clone(), frame=1)]
        velocity_field.flowing_frames(
            partial(play, matrix=(N, N)), seq, maps, SCANNER, flows, [None, None]
        )


def test_every_beat_of_an_irregular_rhythm_has_its_own_stroke():
    seq, maps = sequence(dummies=10), patient()
    v = torch.zeros((2, 3, *maps.pd.shape))
    v[0, 1, 20:30, 22:36], v[1, 0, 20:30, 22:36] = 60.0, -80.0
    beat = Heartbeat(600.0, beats_ms=(600.0, 300.0) * 40, strengths=(1.0, 0.5) * 40)
    got = played(seq, replace(maps, flow=VelocityField(v, heartbeat=beat))).signal
    times = np.asarray([e.t_excitation_s for e in seq.timeline()])
    states, which = instants(times, beat, 2, seq.timeline()[0].tr_s)
    assert len({s.stroke for s in states}) > 1
    of = np.repeat(which, got.shape[1] // len(which))
    for i, s in enumerate(states):
        one = VelocityField(v[s.frame] * s.stroke)
        want = played(seq, replace(maps, flow=one)).signal[:, of == i]
        assert float((got[:, of == i] - want).abs().max()) < 1e-5 * float(got.abs().max())


@pytest.mark.parametrize("anatomy", ["abdomen", "heart"])
def test_the_vessels_get_the_stated_speeds(anatomy):
    maps = patient(anatomy)
    field = vf.vessel_velocity(maps, frames=8, profile="plug")
    blood = maps.labels == maps.label_names.index("blood")
    speed = field.velocity_cm_s.norm(dim=1)
    assert not speed[:, ~blood].any(), "only blood moves"
    names = field.record["vessels"]
    assert "aorta" in names
    want = max(abs(vf.waveform(vf.VESSELS["aorta"], (i + 0.5) / 8)) for i in range(8))
    assert float(speed.max()) == pytest.approx(want, rel=1e-5)
    laminar = vf.vessel_velocity(maps, frames=8).velocity_cm_s.norm(dim=1)
    assert float(laminar[:, blood].mean()) < float(speed[:, blood].mean())


def test_a_jet_is_fast_in_the_core_and_slow_beside_it():
    maps = patient("abdomen")
    plain = vf.vessel_velocity(maps, frames=8, profile="plug")
    jet = vf.vessel_velocity(maps, frames=8, profile="plug", jet=vf.Jet("aorta", 0.5, 300.0))
    moving = (plain.velocity_cm_s != 0).any(0).any(0)
    stopped = moving & ~(jet.velocity_cm_s != 0).any(0).any(0)
    assert stopped.any()
    assert float(jet.velocity_cm_s.norm(dim=1).max()) > 2 * float(
        plain.velocity_cm_s.norm(dim=1).max()
    )
    with pytest.raises(ValueError, match="no 'left_ventricle'"):
        vf.vessel_velocity(maps, jet=vf.Jet("left_ventricle", 0.5))


def test_the_brain_has_vessels_only_when_asked():
    maps = pt.render_patient(
        pt.PatientSpec("brain", "healthy", 1), matrix=64, fov_mm=220.0, field_t=3.0
    )
    with pytest.raises(ValueError, match="no blood"):
        vf.vessel_velocity(maps)
    with_vessels = vf.add_cerebral_vessels(maps)
    field = vf.vessel_velocity(with_vessels, frames=4)
    assert set(field.record["vessels"]) == set(with_vessels.record["cerebral_vessels"])


def test_refusals():
    maps = patient()
    field = vf.vessel_velocity(maps, frames=4)
    with pytest.raises(ValueError, match="served by play"):
        scan(sequence(), replace(maps, flow=field), SCANNER, noise_seed=None)
    with pytest.raises(ValueError, match="profile"):
        vf.vessel_velocity(maps, profile="blunt")
    with pytest.raises(ValueError, match="frame or heartbeat"):
        VelocityField(field.velocity_cm_s, heartbeat=Heartbeat(900.0), frame=1)
    with pytest.raises(TypeError, match="BloodFlow or a VelocityField"):
        played(sequence(), replace(maps, flow=3))
    assert BloodFlow().profile == "laminar"


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_cpu_and_cuda_agree():
    seq = sequence()
    out = []
    for device in DEVICES:
        maps = patient(device=device)
        field = vf.vessel_velocity(maps, frames=4, heartbeat=Heartbeat(900.0))
        out.append(played(seq, replace(maps, flow=field)).signal.cpu())
    assert torch.allclose(out[0], out[1], atol=float(out[0].abs().max()) * 1e-4)
