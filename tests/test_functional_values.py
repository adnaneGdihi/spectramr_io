"""Published sizes of the functional twin: the table and its refusals, the signal change and decay they
give in a played series, and the physiological noise against the relation of Krueger and Glover."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from spectramr_io import patient_twin as pt
from spectramr_io.functional_noise import PhysiologicalNoise, draw_noise
from spectramr_io.functional_nuisance import HeadMotion, Nuisance, draw_poses
from spectramr_io.functional_paradigm import HRF, Events, Rest
from spectramr_io.functional_regions import PATIENT_SPREAD, FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.functional_tissue import t2_prime_map
from spectramr_io.functional_values import published_table, temporal_snr, value
from spectramr_io.patient_motion import draw_physiology
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_ops import tissue_mask

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 32
ALWAYS = Events((-60.0,), (6000.0,))


def head(field=3.0, device="cpu", slices=1):
    spec = pt.PatientSpec("brain", "healthy", 3)
    return render_volume(
        spec, matrix=N, fov_mm=224, slices=slices, slice_mm=5.0, field_t=field, device=device
    )


def series(maps, volumes, spec, *, te=30.0, tr=2.0, **kw):
    scanner = ScannerCondition(maps[0].field_t, n_coils=2, coil_seed=1)
    proto = FunctionalProtocol(volumes, matrix=(N, N), dwell_us=8.0, tr_s=tr, te_ms=te)
    return functional_series(maps, scanner, proto, spec, **{"noise_seed": None, **kw})


def test_every_row_has_its_source_and_values_are_marked():
    rows = published_table()
    assert len(rows) >= 18 and all(r["doi"].startswith("10.") and r["note"] for r in rows)
    assert value("bold_r2_star", 3.0).value == 0.98
    assert value("bold_r2_star", 2.89).status == "measured"
    between = value("bold_r2_star", 5.0)
    assert between.status == "interpolated"
    assert between.value == pytest.approx((0.98 + 2.55) / 2)
    # Relaxation is linear in the field as a rate.
    star = value("t2_star_white_matter", 5.0).value
    assert 1 / star == pytest.approx((1 / 54.6 + 1 / 28.6) / 2)
    deep = value("t2_star_deep_grey", 0.55)
    line = 1 / 58.5 - (0.95 / 1.5) * (1 / 45.6 - 1 / 58.5)
    assert deep.status == "extrapolated" and 1 / deep.value == pytest.approx(line)
    assert value("noise_ratio", 0.55).status == "extrapolated"
    for field in (0.047, 0.3, 9.4):
        with pytest.raises(ValueError, match="nothing was measured"):
            value("bold_r2_star", field)
    with pytest.raises(ValueError, match="no published value"):
        value("cbf", 3.0)


@pytest.mark.parametrize("field,te,fall", [(0.55, 80, 0.26), (1.5, 50, 0.51), (3.0, 35, 0.98), (7.0, 25, 2.55)])  # fmt: skip
def test_the_published_response_is_te_times_the_measured_fall(field, te, fall):
    """The largest sample, at the centre of k-space, of a brain that is active everywhere."""
    maps = head(field)
    every = torch.ones((1, 1, *maps[0].pd.shape), dtype=torch.bool)
    spec = FunctionalSpec(ALWAYS, 1, amplitude_per_s="published", hrf=HRF(spread=0.0), masks=every)
    on, off = (
        series(maps, 1, s, te=float(te))
        for s in (spec, dataclasses.replace(spec, amplitude_per_s=0.0))
    )
    centre = (0, 0, slice(None), N // 2, N // 2)
    change = 100 * (on.kspace[centre].abs() / off.kspace[centre].abs() - 1)
    np.testing.assert_allclose(change.numpy(), 100 * math.expm1(fall * te * 1e-3), rtol=0.01)
    assert on.record["amplitude"]["status"] == "measured"


@pytest.mark.parametrize("field", [0.55, 1.5, 3.0, 7.0])
def test_published_t2_star_is_that_of_the_tissue(field):
    maps = head(field)[0]
    prime = t2_prime_map(maps, table="published")
    star = 1 / (1 / maps.t2_ms + 1 / prime)
    for tissue in ("cortical_grey", "white_matter", "deep_grey"):
        t2 = float(maps.t2_ms[tissue_mask(maps, tissue)].median())
        got = float(star[tissue_mask(maps, tissue)].median())
        # A T2 below the measured T2* stays as it is: there is no negative dephasing.
        assert got == pytest.approx(min(t2, value(f"t2_star_{tissue}", field).value), rel=0.01)
    with pytest.raises(ValueError, match="'published'"):
        t2_prime_map(maps, table="measured")


@pytest.mark.parametrize("device", DEVICES)
def test_the_noise_of_every_cell_is_that_of_its_tissue(device):
    maps = head(device=device, slices=2)
    noise = PhysiologicalNoise(ratio=0.01, patient_spread=0.0)
    times = np.arange(20000)[:, None] * 0.37 + np.array([0.0, 1.0])
    drawn = draw_noise(noise, maps, [0.0, 5.0], times, 4)
    size = np.array(drawn.sizes)
    np.testing.assert_allclose(drawn.courses[:, 0].std(0), size, rtol=0.08)
    np.testing.assert_allclose(np.corrcoef(drawn.courses[:, 0].T), np.eye(len(size)), atol=0.1)
    variance = torch.einsum(
        "q,qzyx->zyx", torch.tensor(size**2, device=device).float(), drawn.weights**2
    )
    for tissue, ratio in (("cortical_grey", 0.01), ("white_matter", 0.0079), ("csf", 0.0142)):
        cells = torch.stack([tissue_mask(m, tissue) for m in maps])
        assert float(variance[cells].mean().sqrt()) == pytest.approx(ratio, rel=0.01)
    slow = torch.einsum(
        "q,qzyx->zyx", torch.tensor(size**2, device=device).float()[:6], drawn.weights[:6] ** 2
    )
    grey = torch.stack([tissue_mask(m, "cortical_grey") for m in maps])
    # Everywhere, not in the mean alone, for the parts that act everywhere.
    assert (slow[grey] / (0.85 * 1e-4) - 1).abs().max() < 1e-3


def test_the_spectra_are_those_of_the_sources():
    maps = head()
    dt, count = 0.1, 16384
    noise = PhysiologicalNoise(ratio=0.01, patient_spread=0.0, patterns=12)
    drawn = draw_noise(noise, maps, [0.0], np.arange(count)[:, None] * dt, 9)
    power = np.abs(np.fft.rfft(drawn.courses[:, 0] * np.hanning(count)[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(count, dt)
    slow, breath, heart = (power[:, 12 * i : 12 * i + 12].sum(1) for i in range(3))
    share = lambda p, low, high: p[(f >= low) & (f < high)].sum() / p.sum()  # noqa: E731
    assert share(slow, 0.004, 0.101) > 0.99
    # 1/f: the same power in every octave.
    assert share(slow, 0.0125, 0.025) == pytest.approx(share(slow, 0.05, 0.1), rel=0.3)
    body = draw_physiology(9)
    rate, beat = 1 / body.breathing.period_s, 1e3 / body.heartbeat.rr_ms
    assert share(breath, 0.7 * rate, 1.3 * rate) > 0.98
    assert share(heart, 0.8 * beat, 1.2 * beat) == pytest.approx(0.8, abs=0.03)
    assert share(heart, 1.7 * beat, 2.3 * beat) == pytest.approx(0.2, abs=0.03)


def test_the_temporal_snr_follows_krueger_and_glover():
    """Image and temporal SNR of white matter in a series, against the closed relation."""
    maps = head()
    spec = FunctionalSpec(ALWAYS, 1, regions=0)
    inside = (
        torch.nn.functional.avg_pool2d(tissue_mask(maps[0], "white_matter").float()[None], 4, 2, 1)[
            0
        ]
        > 0.99
    )
    assert int(inside.sum()) > 40
    seen, want, thermal = [], [], []
    for seed in range(4):
        noise = PhysiologicalNoise(ratio=0.012, patient_spread=0.0)
        kw = {"method": "shared", "tr": 3.1}
        still = series(maps, 150, spec, noise_seed=seed, **kw).magnitude()[:, 0, inside]
        moving = series(
            maps, 150, spec, noise_seed=seed, nuisance=Nuisance(seed=seed, noise=noise), **kw
        )
        out = moving.magnitude()[:, 0, inside]
        snr0 = (still.mean(0) / still.std(0)).double()
        ratio = moving.noise_ratio[0, inside].double()
        np.testing.assert_allclose(ratio.numpy(), 0.012 * 0.79, rtol=0.35)
        thermal.append(float((snr0**-2).mean()))
        seen.append(float((out.std(0) / out.mean(0)).double().square().mean()))
        want.append(
            float(
                np.mean(
                    [
                        temporal_snr(a, b) ** -2
                        for a, b in zip(snr0.tolist(), ratio.tolist(), strict=True)
                    ]
                )
            )
        )
    assert math.sqrt(np.mean(seen)) == pytest.approx(math.sqrt(np.mean(want)), rel=0.12)
    assert np.mean(thermal) < 0.8 * np.mean(want)


def test_slow_noise_grows_with_the_echo_time_and_the_cardiac_part_does_not():
    maps = head()
    at = np.zeros((1, 1, 2))
    for name, power in (("low_frequency", 1), ("respiratory", 1), ("cardiac", 0)):
        shares = {s: float(s == name) for s in ("low_frequency", "respiratory", "cardiac")}
        noise = PhysiologicalNoise(ratio=0.01, te_ms=30.0, patient_spread=0.0, **shares)
        drawn = draw_noise(noise, maps, [0.0], at, 2)
        early, late = (drawn.ratio_map(maps, te)[0] for te in (0.03, 0.06))
        cells = early > 0
        np.testing.assert_allclose((late[cells] / early[cells]).numpy(), 2.0**power, rtol=1e-5)


def test_the_two_ratios_measured_at_3_t_go_by_name():
    maps, at = head(), np.arange(4.0)
    draws = {
        r: draw_noise(PhysiologicalNoise(ratio=r, patient_spread=0.0), maps, [0.0], at, 2)
        for r in (None, "kruger_2001", "gonzalez_castillo_2011", 0.0067)
    }
    assert np.array_equal(draws[None].courses, draws["kruger_2001"].courses)
    assert np.array_equal(draws[0.0067].courses, draws["gonzalez_castillo_2011"].courses)
    assert draws["kruger_2001"].record["ratio"] == pytest.approx(1 / 88.5)
    low = draws["gonzalez_castillo_2011"].record
    assert low["ratio"] == 0.0067 and low["doi"] == ("10.1016/j.neuroimage.2010.11.020",)
    assert draws[0.0067].record["status"] == "given"
    with pytest.raises(ValueError, match="measured at 3.0 T"):
        draw_noise(PhysiologicalNoise(ratio="kruger_2001"), head(7.0), [0.0], at, 2)


def test_patients_and_regions_differ_by_the_spread_asked_for():
    draws = np.stack([
        FunctionalSpec(ALWAYS, s, regions=6, amplitude_spread=(PATIENT_SPREAD, 0.1)).amplitudes(3.0)[0]
        for s in range(2000)
    ])  # fmt: skip
    assert draws.mean() == pytest.approx(0.8, rel=0.02) and draws.min() > 0
    patient = draws.mean(1)
    assert patient.std() / patient.mean() == pytest.approx(
        math.hypot(0.2, 0.1 / math.sqrt(6)), rel=0.08
    )
    assert (draws / patient[:, None]).std() == pytest.approx(0.1 * math.sqrt(5 / 6), rel=0.08)
    plain, _ = FunctionalSpec(ALWAYS, 1).amplitudes(1.5)
    np.testing.assert_array_equal(plain, 0.8 * 1.5 / 3.0)


def test_published_nuisances():
    n = Nuisance.published(3.0, 300.0, seed=2)
    assert n.drift_hz == pytest.approx(1.8) and n.respiration_b0_hz == pytest.approx(
        1.277, rel=1e-3
    )
    assert Nuisance.published(7.0, 300.0).respiration_b0_hz == pytest.approx(2.98, rel=1e-3)
    steps = np.abs(
        np.diff(draw_poses(HeadMotion(jerk_rate=0.0, step_mm=0, step_deg=0), 4000, 1), axis=0)
    )
    # Framewise displacement: a rotation counts on a sphere of 50 mm.
    moved = steps @ [1.0, 1.0, math.radians(1.0) * 50.0]
    assert moved.mean() == pytest.approx(0.114, rel=0.03)
    with pytest.raises(ValueError, match="measured from"):
        Nuisance.published(0.047, 300.0)
    maps = head()
    out = series(maps, 3, FunctionalSpec(ALWAYS, 1, amplitude_per_s="published"), nuisance=n,
                 noise_seed=1)  # fmt: skip
    assert torch.isfinite(out.kspace.abs()).all()
    assert out.record["physiological_noise"]["status"] == "measured"
    assert out.record["r2_prime"] == "published"
    grey = out.record["r2_prime_published"][0]["cortical_grey"]
    assert grey["value"] == 59.7 and grey["r2_prime_per_s"] > 0


@pytest.mark.parametrize(
    "make",
    [
        lambda: FunctionalSpec(ALWAYS, 1, amplitude_per_s="typical"),
        lambda: FunctionalSpec(Rest(), 1, amplitude_per_s="published"),
        lambda: FunctionalSpec(ALWAYS, 1, amplitude_spread=(0.2, 1.5)),
        lambda: PhysiologicalNoise(cardiac=0.5),
        lambda: PhysiologicalNoise(ratio=-0.1),
        lambda: PhysiologicalNoise(ratio="kruger"),
        lambda: PhysiologicalNoise(patterns=0),
        lambda: PhysiologicalNoise(cycle_length_mm=0.0),
    ],
)
def test_unknown_sizes_are_refused(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.skipif(len(DEVICES) == 1, reason="needs CUDA")
def test_the_noise_is_the_same_on_cuda():
    spec = FunctionalSpec(ALWAYS, 2, radius_mm=15)
    nuisance = Nuisance(noise=PhysiologicalNoise(), motion=HeadMotion(walk_mm=0.5), seed=3)
    for method in ("tissues", "shared"):
        a, b = (series(head(device=d), 4, spec, nuisance=nuisance, method=method) for d in DEVICES)
        assert (a.kspace - b.kspace.cpu()).abs().amax() < 1e-3 * a.kspace.abs().amax()


@pytest.mark.parametrize("field,cortex", [(1.5, 89.3), (3.0, 59.7), (7.0, 32.7)])
def test_a_series_decays_with_the_measured_t2_star(field, cortex):
    """Two echo times of a scan: the decay of voxels of cortex alone, without a field."""
    maps = render_volume(pt.PatientSpec("brain", "healthy", 3), matrix=64, fov_mm=192, slices=1,
                         slice_mm=3.0, field_t=field)  # fmt: skip
    scanner = ScannerCondition(field, n_coils=2, coil_seed=1)
    images = [
        functional_series(
            maps, scanner,
            FunctionalProtocol(1, fov_mm=(192.0, 192.0), dwell_us=4.0, tr_s=6.0, te_ms=te),
            FunctionalSpec(ALWAYS, 1, regions=0), noise_seed=None,
        ).magnitude()[0, 0]
        for te in (35.0, 55.0)
    ]  # fmt: skip
    # Deep in a tissue: the decay of its neighbours blurs into thin cortex.
    white, grey = (
        torch.nn.functional.avg_pool2d(tissue_mask(maps[0], t).float()[None], 2)[0] == 1
        for t in ("white_matter", "cortical_grey")
    )
    star = 20.0 / (images[0] / images[1]).log()
    core = -torch.nn.functional.max_pool2d(-white.float()[None], 5, 1, 2)[0] == 1
    want = value("t2_star_white_matter", field).value
    assert int(core.sum()) > 30
    assert float(star[core].median()) == pytest.approx(want, rel=0.04)
    assert float(star[grey].median()) == pytest.approx(cortex, rel=0.15)


def test_a_field_without_a_measured_t2_star_is_refused_by_name():
    maps = head(0.3)
    with pytest.raises(ValueError, match="'assumed'"):
        series(maps, 1, FunctionalSpec(ALWAYS, 1))
    assert (
        series(maps, 1, FunctionalSpec(ALWAYS, 1), r2_prime="assumed").record["r2_prime"]
        == "assumed"
    )
