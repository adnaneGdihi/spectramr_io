"""The gradients and RF of a ``.seq`` file as samples, against the file's own numbers and k-space."""

import numpy as np
import pytest
import torch
from _twin_helpers import GAMMA, pair_seq, sequence
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_safety import iec_pns, sequence_rf_exposure

AMP = 40e-3  # T/m, reached in 0.5 ms


def test_the_samples_lie_on_the_trapezoids_of_the_file():
    seq = read_pulseq(pair_seq(AMP * GAMMA))
    g = seq.gradients()
    t = np.arange(len(g)) * 1e-5
    assert t[-1] == pytest.approx(seq.duration_s) and not g[:, 1:].any()
    lobe = lambda at: np.interp(t - at, [0, 0.5e-3, 20e-3, 20.5e-3], [0, AMP, AMP, 0])  # noqa: E731
    np.testing.assert_allclose(g[:, 0], lobe(1e-3) + lobe(36e-3), atol=1e-9)
    # A window, off the raster of the first call, is the same waveform; past the end it is 0.
    late = seq.gradients(4e-6, start_s=0.99e-3, duration_s=1e-3)
    assert len(late) == 251
    np.testing.assert_allclose(
        late[:, 0], np.interp(0.99e-3 + 4e-6 * np.arange(251), t, g[:, 0]), atol=1e-9
    )
    assert not seq.gradients(start_s=seq.duration_s, duration_s=1e-3)[1:].any()


def test_the_integral_of_the_samples_is_the_k_space_of_the_readouts():
    seq = sequence(ny=8, nx=8)
    dt = 1e-6
    for event in seq.timeline()[:8:3]:
        exc, ref = event.t_excitation_s, event.t_refocusing_s
        g = seq.gradients(dt, start_s=exc, duration_s=event.sample_times_s[-1] - exc + dt) * GAMMA
        moment = np.concatenate([np.zeros((1, 3)), np.cumsum((g[1:] + g[:-1]) * dt / 2, axis=0)])
        at = lambda s: np.stack(  # noqa: E731
            [np.interp(np.atleast_1d(s) - exc, np.arange(len(g)) * dt, m) for m in moment.T], -1
        )
        k = at(event.sample_times_s) - 2 * at(ref)
        np.testing.assert_allclose(k, event.k, atol=1e-3 * np.abs(event.k).max())


def test_a_file_reaches_the_stimulation_and_rf_estimates():
    seq = read_pulseq(pair_seq(AMP * GAMMA))
    got = iec_pns(torch.from_numpy(seq.gradients()), 1e-5, reach_m=0.4)
    # 80 T/m/s for 0.5 ms at 0.4 T per T/m, against 80 % of 20 T/s (1 + 0.36 / 0.5).
    want = 80 * 0.4 / (0.8 * 20 * (1 + 0.36 / 0.5)) * 100
    assert float(got["percent"][:, 0].max()) == pytest.approx(want, rel=1e-6)
    energy = (2500**2 + 5000**2) * 100e-6 / 42.576**2
    rf = sequence_rf_exposure(seq)
    assert rf["pulses"] == 2 and rf["energy_ut2_s"] == pytest.approx(energy, rel=1e-6)
    assert rf["b1rms_ut"] == pytest.approx(np.sqrt(energy / seq.duration_s), rel=1e-6)
    assert sequence_rf_exposure(seq, period_s=1.0)["b1rms_ut"] == pytest.approx(energy**0.5)


def test_refusals():
    seq = read_pulseq(pair_seq(AMP * GAMMA))
    for kw in ({"dt_s": 0.0}, {"duration_s": -1.0}, {"start_s": seq.duration_s + 1}):
        with pytest.raises(ValueError, match="duration_s"):
            seq.gradients(**kw)
    with pytest.raises(ValueError, match="start_s"):
        seq.gradients(start_s=-1e-3)
    with pytest.raises(ValueError, match="period|s of it"):
        sequence_rf_exposure(seq, period_s=1e-6)
