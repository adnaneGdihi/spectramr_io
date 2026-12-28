"""How a ventricle fills: the published rates, the atrium, and rhythms without it."""

import numpy as np
import pytest
from spectramr_io import heart_filling as hf
from spectramr_io import heart_rhythm as hr
from spectramr_io.patient_twin import PatientSpec, render_phases
from spectramr_io.rhythm_draws import draw_beats

S = np.linspace(0, 1, 100001)


def peaks(filling, rr=0.925):
    """The peak rates of the early and of the late filling, volumes per second."""
    rate = np.gradient(hf.volume(hr.contraction(S, filling)), S) / rr
    late = 1 - filling.atrial < S
    return rate[~late].max(), rate[late].max()


@pytest.mark.parametrize(
    ("age", "sex", "want"),
    [
        (None, "all", (3.58, 2.5)), (25, "male", (4.7, 1.6)), (75, "male", (2.2, 3.6)),
        (45, "female", (4.0, 2.1)), (30, "all", (4.55, 1.7)),
    ],
)  # fmt: skip
def test_the_published_rates_come_out(age, sex, want):
    assert peaks(hf.Filling.published(age, sex)) == pytest.approx(want, rel=2e-3)


def test_the_default_is_the_mean_of_all_adults():
    all_ages = hf.Filling.published()
    assert (hf.ADULT.early, hf.ADULT.left) == pytest.approx((all_ages.early, all_ages.left), abs=5e-4)  # fmt: skip


def test_end_diastole_and_end_systole_are_what_they_were():
    for filling in (hf.ADULT, hf.Filling.published(75, "male"), hf.Filling(0.25, 0.0)):
        got = hr.contraction([0.0, 0.35, 1.0 - 1e-12], filling)
        assert got == pytest.approx([0, 1, 0], abs=1e-12)
        beat = hr.contraction(S, filling)
        assert beat.min() >= 0 and beat.max() <= 1
        assert (np.diff(beat[S > 0.35]) <= 1e-12).all()  # it fills without a pause backwards
    # Without the part of the atrium it is the cosine to 0.60 of the interval.
    old = np.where(S < 0.6, 0.5 * (1 + np.cos(np.pi * (S - 0.35) / 0.25)), 0.0)[S >= 0.35]
    assert np.abs(hr.contraction(S[S >= 0.35], hf.Filling(0.25, 0.0)) - old).max() < 1e-12


def test_the_volume_is_that_of_the_patient():
    from spectramr_io.heart_function import HeartFunction

    beats = (0.0, 0.25, 0.7, 1.0)
    maps = render_phases(
        PatientSpec("heart", "healthy", 3, heart=HeartFunction()), [(0.0, b) for b in beats],
        matrix=48, fov_mm=300.0, field_t=1.5,
    )  # fmt: skip
    ml = np.array([m.record["heart"]["now"]["volume_ml"] for m in maps])
    np.testing.assert_allclose(ml / ml[0], hf.volume(beats), rtol=1e-9)


def test_a_fibrillating_atrium_does_not_fill():
    base = hr.Heartbeat(900.0)
    wild = draw_beats(base, "atrial_fibrillation", 3, 60.0)
    assert not any(wild.kicks)
    b = hr._beats(wild)
    assert b["start"][1:].min() >= hf.ADULT.left  # never as full as with the atrium
    regular = hr.Heartbeat(
        900.0, beats_ms=(900.0,) * 6, kicks=(False,) * 6, strengths=(1 - hf.ADULT.atrial_share,) * 6
    )
    b = hr._beats(regular)
    # It ejects down to the same volume, less by what the atrium would have filled.
    np.testing.assert_allclose(b["peak"][1:], 1.0, atol=1e-9)
    np.testing.assert_allclose(b["stroke"][1:], 1 - hf.ADULT.atrial_share, atol=1e-9)
    at = hr.heart_state(np.arange(0.9, 5.3, 0.01), regular, 0.01)
    assert (
        np.abs(at.contraction - hf.ADULT.left) < 1e-9
    ).mean() > 0.3  # the pause lasts to the R wave


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: hf.Filling(0.0, 0.2), "early and atrial > 0"),
        (lambda: hf.Filling(0.2, 1.0), "left in"),
        (lambda: hf.Filling(0.55, 0.2), "0.65 of a diastole"),
        (lambda: hf.Filling.published(20), "ages of 25 to 75"),
        (lambda: hf.Filling.published(40, "men"), "is not one of"),
        (lambda: hf.Filling.of_rates(3.0, 40.0), "cannot fill at"),
        (lambda: hr.Heartbeat(900.0, beats_ms=(900.0,) * 2, kicks=(True,)), "kicks: 1 values"),
    ],
)  # fmt: skip
def test_what_cannot_be_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()
