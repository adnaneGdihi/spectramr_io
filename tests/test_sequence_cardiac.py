"""The families of the heart: when they read and invert within the beat, the nulled myocardium, and T1 from a
Look-Locker recovery against a Bloch recursion of its own. SIMULATED data."""

import math

import numpy as np
import pytest
from _family_helpers import FOV, T2, N, centre, e, scan, spoiled_shots, tissue, written
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_cardiac import molli_inversion_times
from spectramr_io.sequence_encoding import encode, played_images, played_kspace
from spectramr_io.sequence_pathway import pulse_times

LGE = {
    "rr_ms": 800.0, "trigger_delay_ms": 600.0, "ti_ms": 300.0, "segments": 8, "te_ms": 4.0,
    "echo_spacing_ms": 9.0, "flip_deg": 15.0, "dummies": 2,
}  # fmt: skip
MOLLI = {"rr_ms": 900.0, "trigger_delay_ms": 600.0, "tr_ms": 5.0, "dwell_us": 8.0, "pulse_ms": 1.0}
SCHEME, FIRST = ((5, 3), (3, 0)), (100.0, 180.0)


def middles(text):
    """The time in ms of the sample nearest to the centre of k-space of every image."""
    code = encode(text)
    k = np.linalg.norm(code.k, axis=1)
    times = np.concatenate([e.sample_times_s for e in code.sequence.timeline()]) * 1e3
    return times[np.flatnonzero(k < 1e-6)]


def test_late_gadolinium_reads_in_one_phase_of_the_heart_after_the_inversion():
    text = written("late_gadolinium", **LGE)
    inversions = np.array([t for t, use in pulse_times(text) if use == "i"]) * 1e3
    np.testing.assert_allclose(inversions, 300.0 + 1600.0 * np.arange(4), atol=0.011)
    # The excitation of the central line lies at the trigger delay.
    assert (middles(text)[0] - 4.0) % 800.0 == pytest.approx(600.0, abs=0.05)
    assert encode(text).sequence.duration_s == pytest.approx(4 * 1.6)


def shots(t1, reference=False):
    events = [(0.0, 180.0)] + [(300 + (i - 4) * 9.0, 15.0) for i in range(8)]
    if reference:
        events += [(1100 + (i - 4) * 9.0, 5.0) for i in range(8)]
    return spoiled_shots(4, period=1600.0, events=events, t1=t1)


@pytest.mark.parametrize("t1", [350.0, 500.0, 900.0])
def test_the_inverted_signal_follows_the_recursion(t1):
    code, signal = scan("late_gadolinium", tissue(t1=t1), **LGE)
    want = abs(shots(t1)[5]) * math.sin(math.radians(15.0)) * e(4.0, T2)
    assert abs(centre(played_kspace(signal, code, (N, N), FOV)[0])) == pytest.approx(
        want, abs=1.5e-3
    )


def test_the_reference_gives_the_sign_of_the_inverted_image():
    signs = []
    for t1 in (300.0, 1200.0):
        code, signal = scan("late_gadolinium", tissue(t1=t1), reference_flip_deg=5.0, **LGE)
        images = played_images(signal, code, (N, N), FOV, "SET")
        image, reference = (centre(images[i][0]) for i in (0, 1))
        mz = shots(t1, reference=True)
        assert abs(reference) == pytest.approx(
            mz[13] * math.sin(math.radians(5.0)) * e(4.0, T2), abs=1.5e-3
        )
        signs.append((image * reference.conjugate()).real / abs(reference))
    assert signs[0] > 0 > signs[1]


def test_molli_reads_every_image_at_its_inversion_time_in_one_phase_of_the_heart():
    text = written("molli", **MOLLI)
    inversions = [t * 1e3 for t, use in pulse_times(text) if use == "i"]
    at = middles(text) - 2.5  # the pulse half a repetition before the echo
    np.testing.assert_allclose(at % 900.0, 600.0, atol=0.05)
    since = [t - max(i for i in inversions if i < t) for t in at]
    want = molli_inversion_times(SCHEME, FIRST, 900.0)
    assert want == [100.0, 1000.0, 1900.0, 2800.0, 3700.0, 180.0, 1080.0, 1980.0]
    np.testing.assert_allclose(since, want, atol=0.05)


def recursion(t1, t2):
    """The signals of ``molli`` from 3 x 3 rotations and relaxation, pulse by pulse."""
    code = read_pulseq(written("molli", **MOLLI).encode())
    m, last, out = np.array([0.0, 0.0, 1.0]), 0.0, []
    pulses = pulse_times(written("molli", **MOLLI))
    reads = iter(middles(written("molli", **MOLLI)))
    read, train = next(reads), 0

    def relaxed(m, t):
        return np.array([m[0] * e(t, t2), m[1] * e(t, t2), 1 + (m[2] - 1) * e(t, t1)])

    for t, use in [*((t * 1e3, use) for t, use in pulses), (code.duration_s * 1e3, "end")]:
        if read is not None and read < t:
            out.append(relaxed(m, read - last)[1])
            read = next(reads, None)
        m = relaxed(m, t - last)
        if use == "i" or t - last > 50.0:
            m[:2] = 0.0  # spoiled between the images
            train = 0
        if use == "i":
            m[2] = -m[2]
        elif use == "e":
            flip = math.radians(35.0 if train else 17.5) * (-1 if train % 2 == 0 else 1)
            c, s = math.cos(flip), math.sin(flip)
            m = np.array([m[0], c * m[1] + s * m[2], c * m[2] - s * m[1]])
            train += 1
        last = t
    return np.array(out)


def fitted_t1(signal):
    """T1 by the three-parameter fit ``a - b exp(-t / T1*)`` and the correction ``T1* (b / a - 1)``."""
    t = np.array(molli_inversion_times(SCHEME, FIRST, 900.0))
    best = math.inf, 0.0
    for star in np.arange(150.0, 2000.0, 1.0):
        basis = np.stack([np.ones(8), -np.exp(-t / star)], 1)
        (a, b), left, *_ = np.linalg.lstsq(basis, signal, rcond=None)
        if left[0] < best[0]:
            best = left[0], star * (b / a - 1)
    return best[1]


@pytest.mark.parametrize(("t1", "t2"), [(700.0, 60.0), (1150.0, 50.0)])
def test_molli_follows_the_recursion_and_maps_t1_a_few_percent_low(t1, t2):
    code, signal = scan("molli", tissue(t1=t1, t2=t2), min_amplitude=3e-3, **MOLLI)
    images = played_images(signal, code, (N, N), FOV, "SET")
    got = np.array([centre(images[i][0]) for i in range(8)])
    got = (got * np.exp(-1j * np.angle(got[4]))).real
    want = recursion(t1, t2)
    np.testing.assert_allclose(got, want * np.sign(want[4]), atol=6e-3)
    assert 0.88 * t1 < fitted_t1(got) < 1.01 * t1


@pytest.mark.parametrize(
    ("family", "options", "match"),
    [
        ("late_gadolinium", {**LGE, "segments": 7}, "segments"),
        ("late_gadolinium", {**LGE, "ti_ms": 700.0}, "trigger_delay_ms"),
        ("late_gadolinium", {**LGE, "beats": 1, "reference_flip_deg": 5.0}, "beats"),
        ("late_gadolinium", {**LGE, "trigger_delay_ms": 1590.0, "beats": 2}, "rr_ms"),
        ("molli", {**MOLLI, "scheme": ((5, 3),)}, "ti_ms"),
        ("molli", {**MOLLI, "scheme": ((0, 3), (3, 0))}, "scheme"),
        ("molli", {**MOLLI, "ti_ms": (20.0, 180.0)}, "ti_ms"),
        ("molli", {**MOLLI, "trigger_delay_ms": 90.0}, "trigger_delay_ms"),
    ],
)
def test_refusals(family, options, match):
    with pytest.raises(ValueError, match=match):
        written(family, **options)
