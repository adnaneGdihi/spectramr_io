"""Pools that exchange, compartments with tensors of their own and labelled blood in a play of any sequence."""

import dataclasses

import numpy as np
import pytest
import torch
from _pulse_helpers import apart, maps, on_cuda
from _spin_helpers import CRUSH, LongBuilder, bound_pools, one_line
from _twin_helpers import sequence as spin_echo
from spectramr_io import gpu
from spectramr_io import tissue_fibres as fb
from spectramr_io.full_pulses import FullPulses
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.perfusion_kinetics import Labelling
from spectramr_io.saturation_scan import SaturationTrain, prepared
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.spin_compartments import (
    exchanging_pools,
    fibre_compartments,
    perfused_pools,
    tensor_pool,
    watson_angles,
)
from spectramr_io.spin_physics import CellPools, LabelledBlood, SpinPhysics
from spectramr_io.tissue_flow import ivim

SCANNER = ScannerCondition(1.5, n_coils=1, coil_seed=None)
WHOLE = FullPulses(slice_bins=1)


def played(seq, m, pools=None, scanner=SCANNER, matrix=None, **kw):
    physics = None if pools is None else SpinPhysics(pools=pools)
    matrix = tuple(n // m.oversample for n in m.pd.shape) if matrix is None else matrix
    return play(seq, m, scanner, matrix=matrix, noise_seed=None, physics=physics, **kw).signal


def saturated(offset_hz, b1_ut, *, flip, tr=100000, n=60):
    """A gradient echo in its steady state with one 10 ms pulse and a spoiler ahead of every excitation."""
    b = LongBuilder()
    for i in range(n + 1):
        if b1_ut:
            b.long_pulse(10000, b1_ut * GAMMA_MHZ_T, hz=offset_hz)
        else:
            b.wait(10000)
        b.grad(1000, z=CRUSH)
        used = one_line(b, flip=flip, phase=(58.5 * i * (i + 1)) % 360, sampled=i == n)
        b.wait(tr - 11000 - used)
    return b.sequence(ideal_spoiling=True)


@pytest.mark.parametrize(
    ("offset_ppm", "b1", "kw"),
    [
        (30.0, 5.0, {}),
        (3.5, 1.0, {"solutes": ("amide",)}),
        (-3.5, 1.0, {"solutes": ("amide",)}),
        (3.5, 1.0, {"solutes": ("amide",), "ratio": 0.0}),
    ],
)
def test_a_saturated_gradient_echo_agrees_with_the_saturation_scan(offset_ppm, b1, kw):
    # The transverse magnetisation dies between two pulses, as ``saturation_scan`` takes it.
    m = maps(t1=900.0, t2=12.0)
    pools, hz = bound_pools(m, **kw), offset_ppm * GAMMA_MHZ_T * 1.5
    held = exchanging_pools(m, pools)
    on, off = (
        float(played(saturated(hz, b, flip=3.0), m, held, pulses=WHOLE).norm()) for b in (b1, 0.0)
    )
    train = SaturationTrain(b1, 10.0, delay_ms=1.05)
    images = [(offset_ppm, b1), (offset_ppm, 0.0)]
    want = prepared(m, pools, SCANNER, train, images, tr_ms=100.0, flip_deg=3.0, steady=True)
    assert on / off == pytest.approx(float(want[0, 5, 6] / want[1, 5, 6]), rel=3e-3)
    assert on / off < 0.7


def test_a_bound_pool_that_does_not_exchange_changes_nothing():
    m = maps()
    seq = saturated(0.0, 0.0, flip=20.0, n=5, tr=20000)
    held = exchanging_pools(m, bound_pools(m, rate=0.0))
    assert apart(played(seq, m, held), played(seq, m)) < 1e-6


def test_hard_and_full_pulses_saturate_the_bound_pool_alike():
    m = maps(t2=40.0)
    held = exchanging_pools(m, bound_pools(m, ratio=0.3, rate=60.0))
    seq = saturated(0.0, 0.0, flip=60.0, n=20, tr=20000)
    hard, full = played(seq, m, held), played(seq, m, held, pulses=WHOLE)
    assert apart(hard, full) < 3e-3
    alone = played(seq, m)
    assert apart(hard, alone) > 0.05


def two_pools(
    m, *, share=(0.6, 0.4), t2=(60.0, 90.0), d=(0.3e-3, 2.0e-3), residence_ms=None, ppm=(0.0, 0.0)
):
    one = torch.ones_like(m.pd).double()
    diffusion = torch.zeros(1, 2, 6, *m.pd.shape, dtype=torch.float64)
    for i in range(2):
        diffusion[0, i, :3] = d[i]
    rate = None
    if residence_ms:
        rate = torch.zeros(2, 2, *m.pd.shape, dtype=torch.float64)
        rate[0, 1], rate[1, 0] = 1e3 / residence_ms, 1e3 / residence_ms * share[0] / share[1]
    return CellPools(
        share=torch.stack([v * one for v in share]), t1_ms=torch.stack([1000 * one] * 2),
        t2_ms=torch.stack([v * one for v in t2]), rate=rate, diffusion=diffusion, shift_ppm=ppm,
    )  # fmt: skip


def karger(seq, *, share, t2, d, residence_ms, until_s, turn_s, begin_s, step=2e-6):
    """The transverse magnetisation of two pools at ``until_s``: the equations stepped in time along the gradients,
    with the moment reversed at ``turn_s``."""
    count = round((until_s - begin_s) / step)
    g = seq.native.gradients(begin_s + 0.5 * step, step, count)
    k = np.array([[0.0, 0.0], [0.0, 0.0]])
    if residence_ms:
        a = 1e3 / residence_ms
        b = a * share[0] / share[1]
        k = np.array([[-a, b], [a, -b]])
    q, f = np.zeros(3), np.array(share, float)
    for i in range(count):
        if abs(begin_s + i * step - turn_s) < 0.5 * step:
            q = -q
        middle = q + 0.5 * step * g[i]
        q = q + step * g[i]
        rate = k - np.diag(1e3 / np.array(t2) + 4e-6 * np.pi**2 * (middle @ middle) * np.array(d))
        f = f + step * (rate @ (f + 0.5 * step * (rate @ f)))
    return f.sum()


@pytest.mark.parametrize("residence_ms", [None, 200.0, 20.0])
def test_a_diffusion_scan_follows_the_equations_of_two_pools_that_exchange(residence_ms):
    seq = spin_echo(b_value=2000.0, dummies=0, lines=(4,))
    m = dataclasses.replace(maps(), slice_mm=5.0)
    given = {
        "share": (0.6, 0.4),
        "t2": (60.0, 90.0),
        "d": (0.3e-3, 2.0e-3),
        "residence_ms": residence_ms,
    }
    event = seq.timeline()[0]
    got = played(seq, m, two_pools(m, **given)).reshape(-1)
    still = {**given, "d": (0.0, 0.0), "residence_ms": None, "t2": (1e9, 1e9)}
    whole = played(seq, m, two_pools(m, **still)).reshape(-1)
    mid = len(got) // 2
    want = karger(
        seq,
        **given,
        begin_s=event.t_excitation_s,
        turn_s=event.t_refocusing_s,
        until_s=float(event.sample_times_s[mid]),
    )
    assert float(got[mid].abs() / whole[mid].abs()) == pytest.approx(want, rel=1e-3)


def test_exchange_changes_the_diffusion_scan():
    seq, m = spin_echo(b_value=2000.0, dummies=0, lines=(4,)), maps()
    slow, fast = (played(seq, m, two_pools(m, residence_ms=r)) for r in (None, 20.0))
    assert apart(fast, slow) > 0.02


def fibres(matrix=8):
    from _patient import render
    from spectramr_io import patient_twin as pt

    return render(pt.PatientSpec("brain", "healthy", 3), matrix=matrix)


UNIT = ScannerCondition(3.0, n_coils=1, coil_seed=None)


def against_scan(b_value, slab, m, pools):
    """``play`` with ``pools`` against ``scan`` of ``slab``."""
    seq = spin_echo(b_value=b_value)
    want = -scan(seq, slab, UNIT, noise_seed=None).kspace.flatten()
    return apart(played(seq, m, pools, UNIT).flatten(), want)


def test_a_tensor_in_play_is_that_of_the_scan():
    from spectramr_io.tissue_micro import diffusion_tensor

    m = fibres()
    rows = tensor_pool(m, diffusion_tensor(m, 3))
    held = dataclasses.replace(m, diffusion=rows.diffusion[0, 0].float().contiguous())
    assert against_scan(1200.0, held, m, rows) < 2e-3
    seq = spin_echo(b_value=1200.0)
    direct = played(seq, held, None, UNIT)
    assert apart(direct, played(seq, m, rows, UNIT)) < 1e-6
    assert apart(direct, played(seq, m, None, UNIT)) > 1e-3


def test_fibres_in_play_are_the_pools_of_the_scan():
    m, micro = fibres(), fb.Microstructure("synthetic", seed=4)
    assert against_scan(2000.0, fb.fibre_pools(m, micro), m, fibre_compartments(m, micro)) < 2e-3


def test_ivim_in_play_is_that_of_the_scan():
    m = fibres()
    assert against_scan(200.0, ivim(m), m, perfused_pools(m)) < 2e-3


@pytest.mark.parametrize("dispersion", [0.02, 0.2, 0.5, 0.9])
def test_the_dispersed_directions_have_the_second_moment_of_watson(dispersion):
    kappa = 1 / np.tan(0.5 * np.pi * dispersion)
    u = (np.arange(400_000) + 0.5) / 400_000
    weight = np.exp(kappa * (u * u - 1))
    cosine, turn = watson_angles(dispersion)
    assert (cosine**2).mean() == pytest.approx((weight * u * u).sum() / weight.sum(), abs=1e-3)
    across = np.sqrt(1 - cosine**2) * np.exp(1j * turn)
    assert abs(across.mean()) < 1e-12 and abs((across**2).mean()) < 1e-12


def test_dispersion_keeps_the_mean_diffusivity_and_blurs_the_directions():
    m, micro = fibres(), fb.Microstructure("synthetic", seed=4)
    sharp, wide = (fibre_compartments(m, micro, dispersion=v) for v in (0.0, 0.3))
    mean = [
        (p.families[:, None, None] * p.share[None, :, None] * p.diffusion).sum((0, 1))
        for p in (sharp, wide)
    ]
    there = m.pd > 0
    trace = [v[:3].sum(0)[there] for v in mean]
    torch.testing.assert_close(trace[1], trace[0], rtol=1e-6, atol=0)
    size = [(v**2).sum(0)[there].mean() for v in mean]
    assert float(size[1]) < float(size[0])


@pytest.mark.skipif(not (gpu.available() and torch.cuda.is_available()), reason="no CUDA device")
def test_the_pools_on_cuda_are_those_of_the_cpu():
    m = maps()
    seq = spin_echo(b_value=1000.0, dummies=1)
    pools = two_pools(m, residence_ms=30.0)
    moved = {n: getattr(pools, n).cuda() for n in ("share", "t1_ms", "t2_ms", "rate", "diffusion")}
    for kw in ({}, {"pulses": WHOLE}):
        host = played(seq, m, pools, **kw)
        device = played(seq, on_cuda(m), dataclasses.replace(pools, **moved), **kw)
        assert device.is_cuda and apart(device.cpu(), host) < 1e-5


def labelled(kind, delay_s, t1=1200.0, **kw):
    """The control less the label over the equilibrium, read by one 90 degree pulse ``delay_s`` after the label began
    (with a pulse of next to nothing at its start, from which the engine counts)."""
    b = LongBuilder()
    b.wait(1000)
    one_line(b, flip=1e-6, phase=0.0, sampled=False)
    before = b.sequence(ideal_spoiling=True).duration_s
    b.wait(round((delay_s - before) * 1e6 / 10) * 10)
    one_line(b, flip=90.0, phase=0.0, sampled=True)
    seq = b.sequence(ideal_spoiling=True)
    reads = seq.timeline()[0].t_excitation_s
    m = maps(t1=t1)
    label = LabelledBlood(
        (reads - delay_s,), 60.0, 0.8, Labelling(label_s=1.0, kind=kind), 1.35, **kw
    )
    out = [
        play(
            seq, m, SCANNER, matrix=m.pd.shape, noise_seed=None, physics=SpinPhysics(label=one)
        ).signal
        for one in (dataclasses.replace(label, control=True), label)
    ]
    return complex(torch.vdot(out[0].flatten(), (out[0] - out[1]).flatten()) / out[0].norm() ** 2)


@pytest.mark.parametrize("kind", ["pseudo_continuous", "pulsed"])
@pytest.mark.parametrize("delay_s", [0.6, 1.3, 2.5])
def test_labelled_blood_is_that_of_the_kinetic_model(kind, delay_s):
    model = Labelling(label_s=1.0, kind=kind)
    after = delay_s - (1.0 if kind == "pseudo_continuous" else 0.0)
    one = torch.tensor(1.0, dtype=torch.float64)
    want = float(model.share(after, 60.0 * one, 0.8 * one, 1.2 * one, 1.35))
    got = labelled(kind, delay_s)
    assert got.real == pytest.approx(want, rel=2e-3, abs=1e-7) and abs(got.imag) < 1e-7
