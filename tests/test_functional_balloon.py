"""The balloon model against its steady state and a fine integration, spin-echo and multi-echo series against closed forms
of the signal, and the default series as it was."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.functional_balloon import Balloon, extraction, steady_state
from spectramr_io.functional_echoes import multi_echo_series
from spectramr_io.functional_layout import R2_SHARE
from spectramr_io.functional_networks import Veins
from spectramr_io.functional_nuisance import HeadMotion, Nuisance
from spectramr_io.functional_paradigm import HRF, Events, Rest, blocks
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.tissue_ops import tissue_mask

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=NEEDS)]
N = 32
SCANNER = ScannerCondition(3.0, n_coils=2, coil_seed=1)
ALWAYS = Events((-100.0,), (900.0,))


def head(device="cpu", slices=1):
    return render_volume(pt.PatientSpec("brain", "healthy", 3), matrix=N, fov_mm=224, slices=slices,
                         slice_mm=5.0, field_t=3.0, device=device)  # fmt: skip


def protocol(volumes, **kw):
    given: dict[str, Any] = {"tr_s": 2.0, "te_ms": 30.0, "dwell_us": 8.0, **kw}
    return FunctionalProtocol(volumes, matrix=(N, N), **given)


def patch(maps):
    h, w = maps[0].pd.shape
    out = torch.zeros((1, len(maps), h, w), dtype=torch.bool, device=maps[0].pd.device)
    out[0, :, h // 2 - 8 : h // 2 + 8, w // 4 : w // 4 + 16] = True
    return out


def same(a, b):
    return torch.equal(torch.view_as_real(a.kspace), torch.view_as_real(b.kspace))


def fine(flow_of, balloon, end, dt=1e-3):
    """Euler steps of 1 ms from rest."""
    v = q = 1.0
    for i in range(round(end / dt)):
        f = flow_of(i * dt)
        out = v ** (1 / balloon.alpha)
        e = 1 - (1 - balloon.extraction) ** (1 / f)
        v, q = (v + dt / balloon.transit_s * (f - out),
                q + dt / balloon.transit_s * (f * e / balloon.extraction - out * q / v))  # fmt: skip
    return v, q


def test_the_model_is_its_equations():
    balloon = Balloon(flow_change=0.6, transit_s=1.3)
    course = lambda t: np.sin(np.clip(t, 0, 10) / 10 * math.pi)[..., None]  # noqa: E731
    times = np.array([2.0, 6.0, 9.0, 14.0])
    got = balloon.respond(course, np.array([0.8]), times)
    for i, t in enumerate(times):
        v, q = fine(lambda s: 1 + 0.6 * float(course(np.asarray(s))[0]), balloon, t)
        assert got.volume[i, 0] == pytest.approx(v, abs=1e-3)
        assert got.deoxyhaemoglobin[i, 0] == pytest.approx(q, abs=1e-3)
    # The volume lags the flow: with the flow back at rest it is still raised.
    late = balloon.respond(course, np.array([0.8]), np.array([10.5]))
    assert late.flow[0, 0] == pytest.approx(1.0) and late.volume[0, 0] > 1.005


def test_the_balloon_alone_leaves_the_undershoot_the_docs_state():
    """A flow without an undershoot, 20 s of activity: 0.05 percent of the peak, and 0.3 at a transit of 4 s."""
    from spectramr_io.functional_paradigm import DT, HRF, hrf_kernel

    t = np.arange(0, 90, DT)
    for hrf, transit_s, want in (
        (HRF(undershoot_ratio=0.0), 2.0, 0.0005), (HRF(undershoot_ratio=0.0), 4.0, 0.0032), (HRF(), 2.0, 0.125),
    ):  # fmt: skip
        kernel = hrf_kernel(hrf)
        flow = np.convolve((t >= 10) & (t < 30), kernel / kernel.sum())[: len(t)]
        course = lambda at, flow=flow: np.interp(at, t, flow)[..., None]  # noqa: E731
        falls = Balloon(transit_s=transit_s).respond(course, np.array([1.0]), t).falls
        assert -falls.min() / falls.max() == pytest.approx(want, rel=0.15)


def test_sustained_activity_reaches_the_steady_state_and_the_amplitude():
    balloon, sizes = Balloon(), np.array([0.8, -0.3])
    got = balloon.respond(lambda t: np.ones((*t.shape, 2)), sizes, np.array([100.0]))
    v, q = steady_state(np.array([1.5, 0.5]), balloon)
    np.testing.assert_allclose(got.volume[0], v, rtol=1e-6)
    np.testing.assert_allclose(got.deoxyhaemoglobin[0], q, rtol=1e-6)
    np.testing.assert_allclose(got.falls[0], sizes, rtol=1e-6)
    assert extraction(1.0, 0.4) == pytest.approx(0.4)
    # A fall of 0.8 1/s at 3 T needs a few percent of venous blood.
    assert 0.02 < balloon.rest_volume(sizes[:1], 3.0)[0] < 0.06


def test_without_a_balloon_the_series_is_the_one_before():
    """The spec's response times its amplitude, and the k-space of a play of that object."""
    maps = head()
    spec = FunctionalSpec(ALWAYS, 1, masks=patch(maps), amplitude_per_s=2.0)
    out = functional_series(maps, SCANNER, protocol(2), spec, noise_seed=None)
    assert out.blood is None and out.record["balloon"] is None
    torch.testing.assert_close(out.courses, torch.full_like(out.courses, 2.0), rtol=1e-5, atol=0)
    flat = dataclasses.replace(Balloon(), flow_t1=False)
    grown = functional_series(maps, SCANNER, protocol(2), spec, noise_seed=None, balloon=flat)
    # Sustained activity has the same fall either way.
    apart = (grown.kspace - out.kspace).abs().max() / out.kspace.abs().max()
    assert float(apart) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_flow_raises_the_signal_through_t1(device):
    """Against plays of the brain with the T1 that the flow makes, in the region."""
    maps = head(device)
    mask = patch(maps)
    grey = tissue_mask(maps[0], "cortical_grey")
    mask[0, 0] &= grey
    # One T1 for the region: what the model takes.
    maps = [dataclasses.replace(maps[0], t1_ms=torch.where(mask[0, 0], 1331.0, maps[0].t1_ms))]
    spec = FunctionalSpec(ALWAYS, 1, masks=mask, amplitude_per_s=0.0)
    balloon = Balloon(flow_change=1.0)
    proto = protocol(1, tr_s=1.0, flip_deg=70.0)
    kw: dict[str, Any] = {"noise_seed": None, "r2_prime": False}
    on = functional_series(maps, SCANNER, proto, spec, balloon=balloon, **kw).kspace
    off = functional_series(maps, SCANNER, proto, spec, **kw).kspace
    per_ms = 60.0 / 6000.0 / 0.9 * 1e-3
    fresh = dataclasses.replace(
        maps[0], t1_ms=torch.where(mask[0, 0], 1 / (1 / 1331.0 + per_ms), maps[0].t1_ms)
    )
    want = functional_series([fresh], SCANNER, proto, spec, **kw).kspace
    change = float((want - off).abs().square().sum().sqrt())
    assert change > 0
    assert float((on - want).abs().square().sum().sqrt()) < 0.03 * change


@pytest.mark.parametrize("device", DEVICES)
def test_a_spin_echo_sees_the_fall_of_r2_alone(device):
    maps = head(device)
    mask = patch(maps)
    mask[0, 0] &= tissue_mask(maps[0], "cortical_grey", "white_matter")
    spec = FunctionalSpec(ALWAYS, 1, masks=mask, amplitude_per_s=2.0)
    proto = protocol(1, family="spin_echo_planar", te_ms=80.0, flip_deg=90.0, tr_s=3.0)
    kw: dict[str, Any] = {"noise_seed": None}
    on = functional_series(maps, SCANNER, proto, spec, **kw)
    off = functional_series(
        maps, SCANNER, proto, dataclasses.replace(spec, amplitude_per_s=0.0), **kw
    )
    # The echo: against the brain with the R2 that falls by a share of the fall of R2*.
    t2 = torch.where(mask[0, 0], 1 / (1 / maps[0].t2_ms - R2_SHARE * 2e-3), maps[0].t2_ms)
    want = functional_series([dataclasses.replace(maps[0], t2_ms=t2)], SCANNER, proto,
                             dataclasses.replace(spec, amplitude_per_s=0.0), **kw)  # fmt: skip
    middle = (0, 0, slice(None), slice(N // 2, N // 2 + 1))
    change = (want.kspace - off.kspace)[middle]
    got = (on.kspace - off.kspace)[middle]
    assert float((got - change).abs().max()) < 0.03 * float(change.abs().max())
    # Away from it the reversible part acts, as in no change of T2.
    first = (0, 0, slice(None), 0)
    a, b = ((x.kspace - off.kspace)[first].abs().max() for x in (on, want))
    assert abs(float(a) - float(b)) > 0.05 * float(b)
    inside = on.region_fraction[0, 0] == 1
    want_percent = 100 * math.expm1(2.0 * R2_SHARE * 0.08)
    assert float(on.percent_change[0][inside].median()) == pytest.approx(want_percent, rel=1e-3)


def test_veins_in_a_spin_echo_fall_by_the_ratio_that_is_given():
    maps = head()
    proto = protocol(1, family="spin_echo_planar", te_ms=80.0, flip_deg=90.0, tr_s=3.0)
    spec = FunctionalSpec(ALWAYS, 1, masks=patch(maps), amplitude_per_s=2.0)
    for ratio in (0.5, 3.0):
        given = dataclasses.replace(spec, veins=Veins(delay_s=0.0, spin_echo=ratio))
        out = functional_series(maps, SCANNER, proto, given, noise_seed=None)
        assert out.record["veins"]["ratio"] == ratio
        assert torch.allclose(out.vein_courses, ratio * out.courses, rtol=1e-5)
        assert float(out.courses.abs().max()) > 0
    with pytest.raises(ValueError, match="spin_echo"):
        Veins(spin_echo=-1.0)


def test_a_spin_echo_series_is_a_play_with_its_field():
    """A static off-resonance and R2' through the series and through ``play``."""
    maps = head()
    proto = protocol(1, family="spin_echo_planar", te_ms=80.0, flip_deg=90.0, tr_s=3.0)
    spec = FunctionalSpec(ALWAYS, 1, amplitude_per_s=0.0)
    shifted = dataclasses.replace(SCANNER, b0_hz=12.0)
    out = functional_series(maps, shifted, proto, spec, noise_seed=None, r2_prime=False)
    direct = play(
        proto.sequence(5.0), maps[0], shifted, matrix=(N, N), noise_seed=None, method="tissues"
    )
    a, b = out.kspace[0, 0].abs().square().sum(), direct.signal.abs().square().sum()
    assert float(a) == pytest.approx(float(b), rel=1e-3)


def test_several_echoes_give_the_true_fall_of_r2_star():
    maps = head()
    spec = FunctionalSpec(
        blocks(on_s=8, off_s=8, count=1), 1, masks=patch(maps), amplitude_per_s=3.0
    )
    proto = protocol(8, dwell_us=4.0)
    moving = Nuisance(seed=4, motion=HeadMotion())
    out = multi_echo_series(
        maps, SCANNER, proto, spec, (16.0, 44.0, 72.0), noise_seed=None, nuisance=moving
    )
    assert out.kspace.shape[:3] == (3, 8, 1) and out.magnitude().shape == (3, 8, 1, N, N)
    assert all(np.array_equal(e.motion, out.echoes[0].motion) for e in out.echoes)
    still = multi_echo_series(maps, SCANNER, proto, spec, (16.0, 44.0, 72.0), noise_seed=None)
    image = still.magnitude()[:, :, 0].double()
    inside = still.echoes[0].region_fraction[0, 0] == 1
    te = torch.tensor(still.te_ms, dtype=torch.float64) * 1e-3
    signal = torch.log(image[..., inside].mean(-1))
    slope = ((te - te.mean())[:, None] * signal).sum(0) / ((te - te.mean()) ** 2).sum()
    fall = slope - slope[0]
    truth = still.echoes[1].courses[:, 0, 0].double()
    assert float(truth.max()) > 1.5
    # The mean over the region mixes tissues, whose edges the image blurs.
    assert float((fall - fall[0] - (truth - truth[0])).abs().max()) < 0.12 * float(truth.max())


def test_the_noise_of_the_echoes_is_their_own():
    maps = head()
    spec = FunctionalSpec(ALWAYS, 1, amplitude_per_s=0.0)
    args = (maps, SCANNER, protocol(2, dwell_us=4.0), spec, (16.0, 44.0))
    a, clean = (multi_echo_series(*args, noise_seed=s) for s in (5, None))
    first, second = (a.kspace - clean.kspace).flatten(1)
    assert not torch.equal(first, second)
    size = lambda x: float(x.abs().square().sum().sqrt())  # noqa: E731
    assert abs(complex((first.conj() * second).sum())) < 0.05 * size(first) * size(second)
    assert torch.equal(multi_echo_series(*args, noise_seed=5).kspace, a.kspace)


def test_rest_veins_and_truth():
    maps = head()
    rest = FunctionalSpec(Rest(), 2, amplitude_per_s=0.5, veins=Veins())
    out = functional_series(maps, SCANNER, protocol(6), rest, noise_seed=None, balloon=Balloon(0.1))
    blood = out.blood or {}
    assert set(blood) == {"flow", "volume", "deoxyhaemoglobin"}
    assert blood["flow"].shape == out.courses.shape
    assert out.vein_courses.shape == out.courses.shape
    # The fall of R2* is the deoxyhaemoglobin lost.
    size = out.courses / (1.0 - blood["deoxyhaemoglobin"])
    torch.testing.assert_close(size, size[:1, :1].expand_as(size), rtol=1e-3, atol=0)
    assert out.record["balloon"]["flow_change"] == 0.1


def test_refusals():
    maps = head()
    spec = FunctionalSpec(ALWAYS, 1)
    for name, value in {
        "flow_change": 0.0,
        "transit_s": 0.1,
        "alpha": 1.0,
        "extraction": 0.0,
    }.items():
        with pytest.raises(ValueError, match=name):
            dataclasses.replace(Balloon(), **{name: value})
    with pytest.raises(ValueError, match="lower flow_change"):
        functional_series(maps, SCANNER, protocol(20), FunctionalSpec(Rest(), 1), noise_seed=None,
                          balloon=Balloon(1.0))  # fmt: skip
    with pytest.raises(ValueError, match="rising echo times"):
        multi_echo_series(maps, SCANNER, protocol(1), spec, (30.0,), noise_seed=None)
    with pytest.raises(ValueError, match="before the one ahead"):
        multi_echo_series(maps, SCANNER, protocol(1), spec, (30.0, 35.0), noise_seed=None)
    spin = protocol(1, family="spin_echo_planar", te_ms=80.0)
    with pytest.raises(ValueError, match="one refocusing pulse"):
        multi_echo_series(maps, SCANNER, spin, spec, (80.0, 160.0), noise_seed=None)
    with pytest.raises(ValueError, match="refocuses the field around veins"):
        functional_series(
            maps, SCANNER, spin, dataclasses.replace(spec, veins=Veins()), noise_seed=None
        )
    assert HRF().undershoot_ratio > 0


@NEEDS
def test_cuda_matches_the_cpu():
    outs = []
    for device in ("cpu", "cuda"):
        maps = head(device)
        spec = FunctionalSpec(blocks(on_s=4, off_s=2, count=1), 1, masks=patch(maps))
        out = functional_series(maps, SCANNER, protocol(4), spec, noise_seed=3, balloon=Balloon())
        outs.append(out.kspace.cpu())
    a, b = outs
    assert float((a - b).abs().max() / a.abs().max()) < 1e-3
