"""The stimulation and RF estimates against hand-worked waveforms. The SAFE numbers here are made up
and describe no scanner."""

import math

import numpy as np
import pytest
import torch
from spectramr_io.sequence_safety import SafeAxis, iec_pns, rf_exposure, safe_pns

DT = 1e-5
AXIS = SafeAxis((0.2, 3.0, 0.5), (0.4, 0.1, 0.5), stim_limit_t_m_s=150.0, g_scale=0.35)
HARDWARE = {"x": AXIS, "y": AXIS, "z": SafeAxis((0.1, 2.0, 1.0), (0.3, 0.3, 0.4), 100.0, 0.3)}


def waveform(n=400, seed=0):
    g = np.random.default_rng(seed)
    steps = g.uniform(-100.0, 100.0, (n, 3)) * DT
    steps[0] = 0.0
    return torch.from_numpy(np.cumsum(steps, axis=0))


def by_recursion(g, hardware):
    slew = np.diff(g.numpy(), axis=0) / DT
    out = np.zeros_like(slew)
    for i, name in enumerate("xyz"):
        axis = hardware[name]
        state = [0.0, 0.0, 0.0]
        for n, s in enumerate(slew[:, i]):
            for j, x in enumerate((s, abs(s), s)):
                a = DT / (axis.tau_ms[j] * 1e-3 + DT)
                state[j] = a * x + (1 - a) * state[j]
            mixed = sum(
                w * v
                for w, v in zip(axis.weights, (abs(state[0]), state[1], abs(state[2])), strict=True)
            )
            out[n, i] = mixed / axis.stim_limit_t_m_s * axis.g_scale * 100
    return out


def test_safe_is_the_three_filter_recursion():
    g = waveform()
    got = safe_pns(g, DT, HARDWARE)
    np.testing.assert_allclose(got["percent"].numpy(), by_recursion(g, HARDWARE), atol=1e-9)
    np.testing.assert_allclose(
        got["total"].numpy(), np.linalg.norm(got["percent"].numpy(), axis=1), atol=1e-12
    )


def test_a_long_constant_slew_settles_at_its_share_of_the_limit():
    g = torch.zeros((5000, 3), dtype=torch.float64)
    g[:, 0] = torch.arange(5000, dtype=torch.float64) * DT * 60.0  # 60 T/m/s for 50 ms
    one = SafeAxis((0.2, 0.3, 0.5), (0.4, 0.1, 0.5), 150.0, 0.35)
    got = safe_pns(g, DT, {"x": one, "y": one, "z": one})["percent"]
    assert float(got[-1, 0]) == pytest.approx(60.0 / 150.0 * 35.0, rel=1e-9)
    assert not got[:, 1:].any()


def test_iec_of_a_trapezoid():
    ramp = torch.arange(21, dtype=torch.float64) * DT * 100.0  # 100 T/m/s for 0.2 ms
    g = torch.zeros((100, 3), dtype=torch.float64)
    g[:21, 0], g[21:61, 0], g[60:81, 0] = ramp, ramp[-1], ramp.flip(0)
    got = iec_pns(g, DT, reach_m=0.2)["percent"]
    want = 100 * 100.0 * 0.2 / (0.8 * 20 * (1 + 0.36 / 0.2))
    np.testing.assert_allclose(got[:20, 0].numpy(), want)
    np.testing.assert_allclose(got[60:80, 0].numpy(), want)
    assert not got[20:60].any() and not got[81:].any()
    first = iec_pns(g, DT, reach_m=0.2, mode="first_level")["percent"]
    assert float(first[0, 0]) == pytest.approx(0.8 * want)


def test_iec_takes_the_effective_duration_of_a_sine():
    n = np.arange(2001)
    g = torch.zeros((2001, 3), dtype=torch.float64)
    g[:, 1] = torch.from_numpy(0.02 * np.sin(2 * np.pi * n / 200))  # 500 Hz, 20 mT/m
    got = iec_pns(g, DT, reach_m=0.2)["percent"][:, 1]
    slew = 0.02 * 2 * math.pi * 500
    d = 0.04 / slew  # peak to peak over the largest slew
    want = 100 * slew * 0.2 / (0.8 * 20 * (1 + 0.36e-3 / d))
    assert float(got[1000]) == pytest.approx(want, rel=0.01)


def test_rf_exposure_of_a_block_pulse():
    rf = torch.full((100,), 425.76, dtype=torch.complex64)  # 10 uT for 1 ms
    got = rf_exposure(rf, DT, period_s=0.1)
    assert float(got["energy_ut2_s"]) == pytest.approx(0.1, rel=1e-6)
    assert float(got["b1rms_ut"]) == pytest.approx(1.0, rel=1e-6)


def test_refusals():
    g = waveform(10)
    with pytest.raises(ValueError, match="no default"):
        safe_pns(g, DT, None)
    with pytest.raises(ValueError, match="x, y and z"):
        safe_pns(g, DT, {"x": AXIS, "y": AXIS})
    with pytest.raises(ValueError, match="sum to 1"):
        SafeAxis((1.0, 1.0, 1.0), (0.5, 0.5, 0.5), 100.0, 0.3)
    with pytest.raises(ValueError, match="positive"):
        SafeAxis((0.0, 1.0, 1.0), (0.4, 0.3, 0.3), 100.0, 0.3)
    with pytest.raises(ValueError, match="start at 0"):
        safe_pns(g + 1.0, DT, HARDWARE)
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        iec_pns(g[:, 0], DT, reach_m=0.2)
    with pytest.raises(ValueError, match="unknown mode"):
        iec_pns(g, DT, reach_m=0.2, mode="second_level")
    with pytest.raises(ValueError, match="reach_m"):
        iec_pns(g, DT, reach_m=0.0)
    with pytest.raises(ValueError, match="shorter"):
        rf_exposure(torch.ones(10), DT, period_s=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_gives_the_cpu_values():
    g, rf = waveform(), torch.randn(64, dtype=torch.complex64)
    pairs = (
        (safe_pns(g.cuda(), DT, HARDWARE), safe_pns(g, DT, HARDWARE)),
        (iec_pns(g.cuda(), DT, reach_m=0.2), iec_pns(g, DT, reach_m=0.2)),
        (rf_exposure(rf.cuda(), DT, period_s=1.0), rf_exposure(rf, DT, period_s=1.0)),
    )
    for got, want in pairs:
        for name, value in want.items():
            assert got[name].device.type == "cuda"
            torch.testing.assert_close(got[name].cpu(), value, atol=1e-9, rtol=1e-12)
