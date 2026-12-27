"""The haemodynamic response and event-related designs, against closed forms and direct sums."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from spectramr_io import patient_twin as pt
from spectramr_io.functional_paradigm import (
    HRF,
    Events,
    hrf_kernel,
    hrf_shape,
    random_events,
    region_courses,
    region_responses,
)
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition


def double_gamma(t, hrf):
    """The response at one time, from the density of a gamma distribution."""

    def density(mean, width):
        x, shape = t - hrf.onset_s, mean / width
        if x <= 0:
            return 0.0
        return math.exp((shape - 1) * math.log(x) - x / width - math.lgamma(shape)) / width**shape

    return density(hrf.response_delay_s, hrf.response_dispersion_s) - hrf.undershoot_ratio * (
        density(hrf.undershoot_delay_s, hrf.undershoot_dispersion_s)
    )


FULL = HRF(5.0, 14.0, 0.9, 1.3, 0.3, spread=0.0, length_s=60.0, onset_s=1.5)


def test_the_course_of_events_is_their_integral_over_the_response():
    events = Events((3.0, 10.5, 12.0), (0.5, 4.0, 1.0), (1.0, 0.5, -2.0))
    times = np.array([0.0, 4.0, 7.3, 13.0, 18.0, 33.0])
    got = region_courses((events,), FULL, [0], times, 1)[:, 0]
    # Midpoints of a finer grid, one event and time at a time.
    step, area = 0.002, 1.0 - FULL.undershoot_ratio
    want = [
        sum(
            w * step * sum(double_gamma(t - o - (i + 0.5) * step, FULL) for i in range(round(d / step)))
            for o, d, w in zip(events.onsets_s, events.durations_s, events.weights, strict=True)
        ) / area
        for t in times
    ]  # fmt: skip
    np.testing.assert_allclose(got, want, atol=0.002)
    assert max(want) > 0.09 and min(want) < -0.1
    # Nothing before the onset of the response.
    assert got[1] == 0.0 and abs(float(hrf_kernel(FULL).sum()) - 1) < 1e-12


@pytest.mark.parametrize("hrf", [HRF(), HRF.published(), FULL, HRF(undershoot_ratio=0.0)])
def test_the_shape_of_a_response(hrf):
    t = np.arange(0, 40, 0.001)
    h = np.array([double_gamma(v, hrf) for v in t[::10]])
    top = h.argmax()
    above = np.flatnonzero(h > h[top] / 2)
    shape = hrf_shape(hrf)
    assert shape["peak_s"] == pytest.approx(t[::10][top], abs=0.03)
    assert shape["width_s"] == pytest.approx((above[-1] - above[0]) * 0.01, abs=0.03)
    assert shape["undershoot"] == pytest.approx(h.min() / h[top], abs=1e-3)


def test_the_published_response_has_the_measured_times_and_range():
    shape = hrf_shape(HRF.published())
    assert shape["peak_s"] == pytest.approx(4.57, abs=0.05)
    assert shape["width_s"] == pytest.approx(4.51, abs=0.05)
    peaks = np.array(
        [hrf_shape(region_responses(HRF.published(), 1, s)[0])["peak_s"] for s in range(200)]
    )
    assert abs(peaks.mean() - 4.57) < 0.25
    assert 3 < np.ptp(peaks.reshape(10, 20), axis=1).mean() < 5


def test_the_spreads_are_those_asked_for():
    count = 4000
    wide = HRF(spread=0.05, dispersion_spread=0.1, undershoot_spread=0.2)
    own = region_responses(wide, count, 3)
    cut = 0.95  # of a normal draw that stops at two standard deviations: 0.952

    def spread(name):
        values = np.array([getattr(r, name) for r in own])
        return values.std() / getattr(wide, name)

    assert spread("response_delay_s") == pytest.approx(0.05 * cut, rel=0.05)
    assert spread("response_dispersion_s") == pytest.approx(0.1 * cut, rel=0.05)
    assert spread("undershoot_ratio") == pytest.approx(0.2 * cut, rel=0.05)
    ratio = {r.undershoot_dispersion_s / r.response_dispersion_s for r in own}
    assert np.ptp(list(ratio)) < 1e-12
    # The spread of a patient moves the regions together.
    alike = [region_responses(HRF(spread=0.0, patient_spread=0.2), 3, s) for s in range(1500)]
    assert all(len({r.response_delay_s for r in p}) == 1 for p in alike)
    delays = np.array([p[0].response_delay_s for p in alike])
    assert delays.std() / 6.0 == pytest.approx(0.2 * cut, rel=0.08)
    undershoot = np.array([p[0].undershoot_delay_s for p in alike])
    np.testing.assert_allclose(undershoot / delays, 16.0 / 6.0)
    # New spreads leave the draws of the old one as they were.
    old = region_responses(HRF(), 3, 5)
    new = region_responses(HRF(dispersion_spread=0.1, undershoot_spread=0.1), 3, 5)
    assert [r.response_delay_s for r in old] == [r.response_delay_s for r in new]


def test_a_random_design_has_the_gaps_and_counts_asked_for():
    design = random_events(3, 400, duration_s=1.5, gap_s=(2.0, 5.0), seed=4, start_s=10.0)
    assert [len(e.onsets_s) for e in design] == [400] * 3
    onsets = np.sort(np.concatenate([e.onsets_s for e in design]))
    gaps = np.diff(onsets) - 1.5
    assert onsets[0] == 10.0 and gaps.min() >= 2.0 and gaps.mean() == pytest.approx(5.0, abs=0.3)
    assert gaps.std() == pytest.approx(3.0, abs=0.3)  # exponential beyond the least gap
    # Which condition follows which is left to chance.
    order = np.concatenate([[c] * 400 for c in range(3)])[
        np.argsort(np.concatenate([e.onsets_s for e in design]))
    ]
    same = np.mean(order[1:] == order[:-1])
    assert same == pytest.approx(1 / 3, abs=0.05)
    again = random_events(3, 400, duration_s=1.5, gap_s=(2.0, 5.0), seed=4, start_s=10.0)
    assert again == design
    assert design != random_events(3, 400, duration_s=1.5, gap_s=(2.0, 5.0), seed=5, start_s=10.0)
    (regular,) = random_events(1, 5, duration_s=0.0, gap_s=(4.0, 4.0), seed=1)
    np.testing.assert_allclose(np.diff(regular.onsets_s), 4.0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))],
)  # fmt: skip
def test_a_series_shows_the_response_of_its_region_to_single_events(device):
    maps = render_volume(
        pt.PatientSpec("brain", "healthy", 3), matrix=32, fov_mm=224, slices=1, slice_mm=5.0,
        field_t=3.0, device=device,
    )  # fmt: skip
    every = torch.ones((1, 1, *maps[0].pd.shape), dtype=torch.bool)
    hrf = dataclasses.replace(HRF.published(), onset_s=0.5, dispersion_spread=0.2)
    (events,) = random_events(1, 3, duration_s=0.5, gap_s=(8.0, 12.0), seed=2, start_s=4.0)
    out = functional_series(
        maps, ScannerCondition(3.0, n_coils=2, coil_seed=1),
        FunctionalProtocol(40, matrix=(32, 32), dwell_us=8.0, tr_s=1.0, te_ms=30.0),
        FunctionalSpec(events, 7, masks=every, hrf=hrf, amplitude_per_s=4.0), noise_seed=None,
    )  # fmt: skip
    (own,) = region_responses(hrf, 1, 7)
    t = out.slice_times_s[:, 0] + 0.030
    kernel = lambda v: double_gamma(v, own) / (1 - own.undershoot_ratio)  # noqa: E731
    want = np.array([
        sum(0.5 * np.mean([kernel(v - o - d) for d in np.linspace(0.0125, 0.4875, 20)]) for o in events.onsets_s)
        for v in t
    ])  # fmt: skip
    centre = out.kspace[:, 0, :, 16, 16].abs()
    change = (centre / centre[0]).log().mean(1).cpu().numpy() / 0.030 / 4.0
    np.testing.assert_allclose(change, want, atol=0.004)
    assert want.max() > 0.08
    (record,) = out.record["responses"]
    assert record["response_delay_s"] == own.response_delay_s
    assert record["peak_s"] == hrf_shape(own)["peak_s"]


def test_wrong_responses_and_designs_are_refused():
    for kw, name in (
        ({"patient_spread": 0.6}, "patient_spread"), ({"dispersion_spread": -0.1}, "dispersion"),
        ({"undershoot_spread": 1.0}, "undershoot_spread"), ({"onset_s": -1.0}, "onset_s"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=name):
            HRF(**kw)
    for args, kw in (
        ((0, 3), {"duration_s": 1.0, "gap_s": (1.0, 2.0)}),
        ((1, 3), {"duration_s": 1.0, "gap_s": (3.0, 2.0)}),
        ((1, 3), {"duration_s": -1.0, "gap_s": (1.0, 2.0)}),
    ):
        with pytest.raises(ValueError, match="random_events"):
            random_events(*args, seed=1, **kw)
