"""Fingerprinting trains against an extended phase graph of their own, and spirals whose turns spread towards the
edge. SIMULATED data."""

import math

import numpy as np
import pytest
import torch
from _family_helpers import T1, T2, N, scan, tissue, written
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_encoding import encode
from spectramr_io.sequence_pathway import pulse_times
from test_sequence_noncartesian import GEOMETRY, error, gridded, phantom, played

FLIPS = (10 + 50 * np.abs(np.sin(np.arange(30) / 9))).tolist()
TRAIN = {"flip_deg": FLIPS, "te_ms": 3.0, "interleaves": 4, "dwell_us": 4.0}
SPIRAL = {
    **GEOMETRY,
    "tr_ms": 60.0,
    "flip_deg": 30.0,
    "dummies": 3,
    "te_ms": 3.0,
    "interleaves": 8,
    "dwell_us": 4.0,
}


def phase_graph(flips, trs, te, t1=T1, t2=T2, ti=None, phases=None, shift=True, recovery=0.0):
    """The magnetisation at every echo: rotations about axes at ``phases`` and one state per repetition."""
    f = np.zeros((3, len(flips) + 2), complex)
    f[2, 0] = 1.0
    e = lambda t: (math.exp(-t / t1), math.exp(-t / t2))  # noqa: E731
    if ti is not None:
        f[2, 0] = 1 - 2 * e(ti)[0]
    out = []
    for i, (flip, tr) in enumerate(zip(np.radians(flips), trs, strict=True)):
        ph = np.radians(phases[i]) if phases else 0.0
        c2, s2, s, c = (
            math.cos(flip / 2) ** 2,
            math.sin(flip / 2) ** 2,
            math.sin(flip),
            math.cos(flip),
        )
        p = np.exp(1j * ph)
        f = np.array([
            [c2, p**2 * s2, -1j * p * s], [p**-2 * s2, c2, 1j / p * s], [-0.5j / p * s, 0.5j * p * s, c],
        ]) @ f  # fmt: skip
        out.append(f[0, 0] * e(te)[1] / p)
        e1, e2 = e(tr)
        f[:2] *= e2
        f[2] *= e1
        f[2, 0] += 1 - e1
        if shift:
            f[0, 1:], f[1, :-1] = f[0, :-1].copy(), f[1, 1:].copy()
            f[0, 0], f[1, -1] = np.conj(f[1, 0]), 0.0
    return np.array(out)


def frames(signal):
    """The first sample of every frame, at the centre of k-space."""
    return signal[0].reshape(len(FLIPS), -1)[:, 0].numpy() / N


def test_the_unbalanced_train_follows_the_phase_graph():
    code, signal = scan("fingerprinting", tr_ms=12.0, ti_ms=20.0, **TRAIN)
    assert code.labels["REP"].tolist() == list(range(len(FLIPS)))
    want = phase_graph(FLIPS, [12.0] * len(FLIPS), 3.0, ti=20.0)
    np.testing.assert_allclose(abs(frames(signal)), abs(want), atol=5e-4)


def test_the_balanced_train_follows_the_phase_graph():
    code, signal = scan("fingerprinting", tr_ms=12.0, ti_ms=20.0, balanced=True, **TRAIN)
    want = phase_graph(
        FLIPS,
        [12.0] * len(FLIPS),
        3.0,
        ti=20.0,
        shift=False,
        phases=[180.0 * (i % 2) for i in range(len(FLIPS))],
    )
    np.testing.assert_allclose(abs(frames(signal)), abs(want), atol=1e-3)
    assert code.b_value < 1.0


def test_tissues_have_different_fingerprints():
    def of(t1, t2):
        s = abs(
            frames(scan("fingerprinting", tissue(t1=t1, t2=t2), tr_ms=12.0, ti_ms=20.0, **TRAIN)[1])
        )
        return s / np.linalg.norm(s)

    one = of(700.0, 90.0)
    assert one @ one == pytest.approx(1.0)
    assert max(one @ of(1400.0, 90.0), one @ of(700.0, 45.0)) < 0.998


def test_every_frame_is_played_as_listed_and_as_many_shots_as_interleaves_fill_it():
    flips, trs, tes = [10.0, 40.0, 25.0], [12.0, 14.0, 13.0], [3.0, 3.5, 3.2]
    options = {"flip_deg": flips, "tr_ms": trs, "te_ms": tes, "interleaves": 4, "dwell_us": 4.0}
    text = written("fingerprinting", shots=4, recovery_ms=50.0, **options)
    times = np.array([t for t, _ in pulse_times(text)]).reshape(4, 3) * 1e3
    np.testing.assert_allclose(np.diff(times, axis=1), [trs[:2]] * 4, atol=1e-6)
    np.testing.assert_allclose(np.diff(times[:, 0]), sum(trs) + 50.0, atol=1e-6)
    events = read_pulseq(text.encode()).timeline()
    late = [(e.sample_times_s[0] - e.t_excitation_s) * 1e3 - 0.002 for e in events]
    np.testing.assert_allclose(late, tes * 4, atol=2e-3)
    code = encode(text)
    k = code.k.reshape(4, 3, -1, 3)
    ends = np.angle(k[:, :, -1, 0] + 1j * k[:, :, -1, 1]) / (np.pi / 2)
    for frame in range(3):
        assert len(set(np.round(ends[:, frame] - ends[0, 0]).astype(int) % 4)) == 4


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"flip_deg": []}, "no frame"),
        ({"tr_ms": [12.0, 13.0]}, "one per flip angle"),
        ({"tr_ms": 5.0}, "tr_ms"),
        ({"balanced": 1}, "balanced"),
        ({"shots": 0}, "shots"),
        ({"ti_ms": 1.0}, "ti_ms"),
    ],
)
def test_refusals(options, match):
    with pytest.raises(ValueError, match=match):
        written("fingerprinting", **{**TRAIN, "tr_ms": 12.0, **options})


def test_a_thinned_spiral_is_nyquist_at_the_centre_and_spreads_to_the_edge():
    code = encode(written("spiral", **SPIRAL, edge_undersampling=3.0))
    k = (code.k[:, 0] + 1j * code.k[:, 1]).reshape(8, -1) * 0.224
    # Where the turns of all interleaves cross one ray from the centre.
    radii = []
    for arm in k:
        turn = np.unwrap(np.angle(arm[1:])) / (2 * np.pi)
        whole = np.arange(math.ceil(turn[0]), math.floor(turn[-1]) + 1)
        radii += np.interp(whole, turn, abs(arm[1:])).tolist()
    radii = np.sort(radii)
    gaps, middle = np.diff(radii), (radii[1:] + radii[:-1]) / 2
    want = 1 + 2 * middle / 16
    assert gaps[middle < 3].max() < 1.6 and gaps[-1] == pytest.approx(want[-1], rel=0.15)
    np.testing.assert_allclose(gaps[2:], want[2:], rtol=0.15)
    full = encode(written("spiral", **SPIRAL))
    assert len(code.k) < 0.75 * len(full.k)


@pytest.mark.parametrize("edge", [1.5, 4.0])
def test_a_thinned_spiral_keeps_the_limits_of_the_gradients(edge):
    seq = read_pulseq(written("spiral", **SPIRAL, edge_undersampling=edge).encode())
    g = seq.gradients(1e-5, duration_s=0.06)[:, :2]
    assert np.linalg.norm(g, axis=1).max() <= 40e-3 * (1 + 1e-6)
    assert np.linalg.norm(np.diff(g, axis=0), axis=1).max() / 1e-5 <= 150.0 * math.sqrt(2) * (
        1 + 1e-3
    )
    assert abs(np.diff(g, axis=0)).max() / 1e-5 <= 150.0 * (1 + 1e-3)


def test_thinning_costs_accuracy_and_one_is_the_old_spiral():
    maps, truth = phantom(1)
    errors = []
    for edge in (1.0, 2.0):
        code, signal = played(written("spiral", **SPIRAL, edge_undersampling=edge), maps)
        errors.append(error(gridded(code, signal), truth))
    assert errors[0] < 0.08 < 2 * errors[1] and errors[0] < errors[1] < 0.2
    assert written("spiral", **SPIRAL, edge_undersampling=1.0) == written("spiral", **SPIRAL)
    with pytest.raises(ValueError, match="edge_undersampling"):
        written("spiral", **SPIRAL, edge_undersampling=0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_plays_the_train_as_the_cpu_does():
    maps = tissue()
    moved = tissue()
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        object.__setattr__(moved, name, getattr(moved, name).cuda())
    want, got = (
        scan("fingerprinting", m, tr_ms=12.0, ti_ms=20.0, **TRAIN)[1].cpu() for m in (maps, moved)
    )
    torch.testing.assert_close(got, want, atol=1e-4 * want.abs().max().item(), rtol=0.0)
