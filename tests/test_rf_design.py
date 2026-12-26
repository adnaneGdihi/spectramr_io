"""Shinnar-Le Roux pulses checked against the designed ripple by a Bloch simulation written here:
one 3x3 rotation per sample about the field (B1, off-resonance), not the design's recursion."""

import numpy as np
import pytest
from spectramr_io.rf_design import multiband, schroeder_phases, slr_pulse


def rotations(pulse, f_hz):
    """``(frequency, 3, 3)`` of the pulse: ``dM/dt = 2 pi (Bx, By, f) x M``."""
    total = np.tile(np.eye(3), (len(f_hz), 1, 1))
    for b1 in pulse.rf_hz:
        axis = np.stack([np.full(len(f_hz), b1.real), np.full(len(f_hz), b1.imag), f_hz], 1)
        size = np.linalg.norm(axis, axis=1)
        x, y, z = (axis / np.maximum(size, 1e-30)[:, None]).T
        o = np.zeros_like(x)
        cross = np.array([[o, -z, y], [z, o, -x], [-y, x, o]]).transpose(2, 0, 1)
        angle = (2 * np.pi * pulse.dt_s * size)[:, None, None]
        total = (np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross) @ total
    return total


def bands(pulse, centre=0.0):
    inside = centre + np.linspace(-pulse.passband_hz, pulse.passband_hz, 101)
    far = np.linspace(pulse.stopband_hz, 4 * pulse.stopband_hz, 200)
    return inside, np.concatenate([centre - far, centre + far])


def errors(kind, pulse):
    """The largest departure from the wanted magnetisation in and outside the slice."""
    out = []
    for f, on in zip(bands(pulse), (True, False), strict=True):
        r = rotations(pulse, f)
        if kind == "inversion":
            out.append(np.abs(r[:, 2, 2] - (-1.0 if on else 1.0)).max())
        elif kind == "refocusing":  # the share of Mxy that comes back conjugated
            back = np.abs((r[:, 0, 0] - r[:, 1, 1]) + 1j * (r[:, 1, 0] + r[:, 0, 1])) / 2
            out.append(np.abs(back - on).max())
        else:
            full = np.sin(np.radians(pulse.flip_deg))
            mxy = np.hypot(r[:, 0, 2], r[:, 1, 2]) / full
            out.append(np.abs(mxy - on).max())
    return out


@pytest.mark.parametrize("phase", ["linear", "minimum", "maximum"])
@pytest.mark.parametrize("kind", ["small_tip", "excitation", "inversion", "refocusing"])
def test_the_profile_keeps_the_designed_ripple(kind, phase):
    more = {"flip_deg": 10.0} if kind == "small_tip" else {}
    pulse = slr_pulse(
        kind, samples=128, duration_ms=4.0, tbw=6.0, phase=phase, d1=0.01, d2=0.01, **more
    )
    inside, outside = errors(kind, pulse)
    print(kind, phase, inside, outside)
    assert inside < 0.0115 and outside < 0.0115


def test_a_linear_phase_pulse_is_symmetric_and_a_minimum_phase_one_is_the_maximum_reversed():
    kw = {"samples": 96, "duration_ms": 3.0, "tbw": 4.0}
    linear = slr_pulse("excitation", **kw).rf_hz
    np.testing.assert_allclose(
        np.abs(linear), np.abs(linear[::-1]), atol=0.02 * np.abs(linear).max()
    )
    early = slr_pulse("excitation", phase="minimum", **kw).rf_hz
    late = slr_pulse("excitation", phase="maximum", **kw).rf_hz
    np.testing.assert_allclose(late, early[::-1])

    def centre(b):
        return (np.arange(96) * np.abs(b) ** 2).sum() / (np.abs(b) ** 2).sum()

    assert centre(early) > 55 and centre(late) < 41


def test_a_small_flip_is_the_integral_of_the_pulse():
    pulse = slr_pulse("small_tip", samples=128, duration_ms=2.0, tbw=4.0, flip_deg=5.0)
    assert np.degrees(abs(2 * np.pi * pulse.rf_hz.sum() * pulse.dt_s)) == pytest.approx(5, abs=0.1)
    assert pulse.passband_hz < 4.0 / 2 / 2e-3 < pulse.stopband_hz


def test_multiband_excites_each_band_and_schroeder_phases_lower_the_peak():
    base = slr_pulse(
        "small_tip", samples=256, duration_ms=4.0, tbw=4.0, flip_deg=8.0, d1=0.002, d2=0.002
    )
    offsets = [-6000.0, -3000.0, 0.0, 3000.0, 6000.0]
    pulse = multiband(base, offsets)
    f = np.array([*offsets, 1500.0, -4500.0])
    mxy = np.hypot(*rotations(pulse, f)[:, :2, 2].T) / np.sin(np.radians(8.0))
    np.testing.assert_allclose(mxy[:5], 1.0, atol=0.03)
    assert mxy[5:].max() < 0.03
    peak = np.abs(base.rf_hz).max()
    flat = np.abs(multiband(base, offsets, phases="zero").rf_hz).max()
    assert flat == pytest.approx(5 * peak, rel=0.05)  # no sample sits at the centre
    assert np.abs(pulse.rf_hz).max() < 0.7 * flat
    assert schroeder_phases(5)[:3] == pytest.approx([0.0, -0.4 * np.pi, -1.2 * np.pi])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"kind": "saturation"}, "unknown pulse kind"),
        ({"phase": "quadratic"}, "unknown phase"),
        ({"flip_deg": 20.0}, "flip_deg"),
        ({"tbw": 1.0}, "transition width"),
        ({"samples": 8}, "samples"),
    ],
)
def test_refusals(options, match):
    kw = {"kind": "excitation", "samples": 64, "duration_ms": 2.0, "tbw": 4.0, **options}
    with pytest.raises(ValueError, match=match):
        slr_pulse(kw.pop("kind"), **kw)


def test_multiband_refusals():
    base = slr_pulse("excitation", samples=64, duration_ms=2.0, tbw=4.0)
    for offsets, phases, match in (
        ([0.0], "zero", "two"),
        ([0.0, 100.0], "zero", "overlap"),
        ([-20000.0, 20000.0], "zero", "beyond"),
        ([-4000.0, 4000.0], "quadratic", "unknown phases"),
    ):
        with pytest.raises(ValueError, match=match):
            multiband(base, offsets, phases=phases)


def test_the_low_pass_is_the_parks_mcclellan_optimum():
    signal = pytest.importorskip("scipy.signal")
    from spectramr_io.rf_design import _lowpass

    for n in (64, 127):
        fp, fs = 3.0 / n / 2, 8.0 / n / 2
        ours, level = _lowpass(n, fp, fs, 0.01, 0.005)
        theirs = signal.remez(n, [0, fp, fs, 0.5], [1, 0], weight=[100, 200], fs=1.0, maxiter=100)

        def worst(h):
            f = np.concatenate([np.linspace(0, fp, 500), np.linspace(fs, 0.499, 2000)])
            a = np.abs(np.exp(-2j * np.pi * np.outer(f, np.arange(n))) @ h)
            return (np.abs(a - (f <= fp)) * np.where(f <= fp, 100, 200)).max()

        assert worst(ours) == pytest.approx(level, rel=0.01)
        assert worst(ours) < 1.01 * worst(theirs)


@pytest.mark.parametrize("phase", ["linear", "maximum"])
def test_long_pulses_are_designed(phase):
    pulse = slr_pulse("excitation", samples=512, duration_ms=6.0, tbw=8.0, phase=phase)
    inside, outside = errors("excitation", pulse)
    assert inside < 0.0115 and outside < 0.0115
