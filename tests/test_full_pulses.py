"""Sequences played with ``pulses=FullPulses()``: offsets, designed pulses, channels and neighbours."""

import dataclasses
from typing import Any, cast

import numpy as np
import pytest
import torch
from _pulse_helpers import GRE, SCANNER, SLICE, N, apart, maps, on_cuda, scan, sequence, stack
from _sequence_helpers import Builder
from spectramr_io.digitiser import Digitiser
from spectramr_io.full_pulses import FullPulses, TransmitArray
from spectramr_io.rf_design import adiabatic_pulse, caipi_phases, multiband, slr_pulse
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_twin import play
from spectramr_io.sequence_multislice import slice_of_readout, slice_sequence

COARSE = FullPulses(slice_bins=15)
TSE = {"tr_ms": 400.0, "te_ms": 20.0, "echo_train": 4, "echo_spacing_ms": 10.0, "dummies": 1}


def blocks():
    b = Builder()
    for i in range(3):
        b.pulse(50.0, 0.0, "e")
        b.grad(1000, x=-0.5 * (N + 10) / 0.16, y=(i - 1) * 6.25)
        b.read(N, 10, 0.16)
        b.grad(1000, z=2000.0)
    return b.sequence()


def test_short_pulses_give_what_hard_ones_do():
    seq = blocks()
    hard = play(seq, maps(), SCANNER, matrix=(N, N), noise_seed=None).signal
    assert apart(scan(seq), hard) < 1e-4
    b0 = dataclasses.replace(SCANNER, b0_hz=2000.0)
    # A fifth of a turn during the pulse is not small.
    away = play(seq, maps(), b0, matrix=(N, N), noise_seed=None).signal
    assert apart(scan(seq, scanner=b0), away) > 1e-3


def test_a_selective_pulse_agrees_with_the_profile_of_the_hard_ones():
    seq = sequence("fast_spin_echo", **TSE)
    errors = ScannerErrors(slice_profile="bloch", slice_bins=45)
    on = dataclasses.replace(SCANNER, errors=errors)
    hard = play(seq, maps(), on, matrix=(N, N), noise_seed=None).signal
    assert apart(scan(seq), hard) < 0.03


@pytest.mark.parametrize("family", ["gradient_echo", "fast_spin_echo"])
def test_a_slice_off_the_centre_is_the_centred_slice_of_a_shifted_object(family):
    kw = GRE if family == "gradient_echo" else TSE
    # Bins that resolve the turns of the spoiler.
    fine = FullPulses(slice_bins=45 if family == "gradient_echo" else 15)
    centred = scan(sequence(family, **kw), full=fine)
    seq = sequence(family, **kw, slice_offset_mm=25.0)
    assert apart(scan(seq, full=fine, offset_mm=25.0), centred) < 2e-3
    # The slice at the centre is not excited. 25 mm are whole turns of the crushers: what they leave of the
    # other coherences has a phase that goes with the place, on a scanner too.
    assert float(scan(seq, full=fine).norm() / centred.norm()) < 0.02


def test_the_field_of_view_moves_along_the_readout():
    centred = scan(sequence(), full=COARSE).reshape(N, N)
    moved = scan(sequence(**GRE, read_offset_mm=30.0), full=COARSE).reshape(N, N)
    images = [torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(v))) for v in (centred, moved)]
    # 30 mm are 3 of the 10 mm pixels; what lay at x lies at x - 30 mm.
    assert apart(images[1], torch.roll(images[0], -3, 1)) < 1e-3


def test_an_offset_readout_carries_the_noise_and_then_meets_the_converter():
    def played(seed, offset, digitiser=None):
        seq = sequence(**GRE, read_offset_mm=offset)
        on = dataclasses.replace(SCANNER, digitiser=digitiser)
        return play(seq, maps(), on, matrix=(N, N), noise_seed=seed, pulses=COARSE)

    exact, noisy = played(None, 30.0), played(5, 30.0)
    noise = noisy.signal - exact.signal
    centred = played(5, 0.0).signal - played(None, 0.0).signal
    # The offset turns the noise with the signal: the same draw, the same size, another phase.
    torch.testing.assert_close(noise.abs(), centred.abs(), atol=1e-5, rtol=0.0)
    assert apart(noise, centred) > 0.1
    out = played(5, 30.0, Digitiser(bits=8))
    lsb = float(out.digitised.lsb)
    # The converter comes last: its samples lie on its steps, half a step from those it was given.
    parts = torch.view_as_real(out.signal).double() / lsb
    torch.testing.assert_close(parts, parts.round(), atol=1e-3, rtol=0.0)
    worst = torch.view_as_real(out.signal - noisy.signal).abs().max()
    assert 0.0 < float(worst) <= 0.51 * lsb


def test_offsets_need_full_pulses():
    for name in ("slice_offset_mm", "read_offset_mm"):
        with pytest.raises(ValueError, match=r"frequency offset.*FullPulses"):
            play(sequence(**GRE, **{name: 5.0}), maps(), SCANNER, matrix=(N, N), noise_seed=None)


def layered(count, slice_mm=1.0, **kw):
    return [maps(slice_mm=slice_mm, **kw) for _ in range(count)]


def test_two_bands_excite_two_slices_at_once():
    one = slr_pulse("small_tip", samples=200, duration_ms=2.0, tbw=4.0, flip_deg=5.0)
    gradient = (one.passband_hz + one.stopband_hz) / (SLICE * 1e-3)
    at = [-12.0, 12.0]
    kw = {**GRE, "flip_deg": 5.0}
    layers = layered(40)
    single = sum(
        stack(sequence(**kw, excitation=one, slice_offset_mm=z), layers, full=COARSE) for z in at
    )
    both = multiband(one, [gradient * z * 1e-3 for z in at], "zero")
    assert apart(stack(sequence(**kw, excitation=both), layers), single) < 5e-3
    # Half a turn on the second band alone: the slices are subtracted.
    apart_ = multiband(one, [gradient * z * 1e-3 for z in at], caipi_phases(2, 2, 1))
    left = stack(sequence(**kw, excitation=apart_), layers)
    assert float(left.norm() / single.norm()) < 0.02


def test_an_adiabatic_inversion_holds_where_a_sinc_does_not():
    pulse = adiabatic_pulse(
        "inversion", samples=1000, duration_ms=8.0, bandwidth_hz=1500.0, peak_hz=1200.0
    )
    low = dataclasses.replace(SCANNER, b1_scale=0.75)
    kw: dict[str, Any] = {
        **TSE,
        "echo_spacing_ms": 24.0,
        "te_ms": 24.0,
        "echo_train": 1,
        "tr_ms": 2000.0,
        "pulse_ms": 8.0,
        "dummies": 0,
    }

    def change(**own):
        """How much B1 changes the signal of an inversion recovery over that without the inversion."""
        with_, without = (
            [scan(sequence("fast_spin_echo", **{**kw, "ti_ms": ti}, **own), scanner=s, full=COARSE, min_amplitude=1e-3)
             for s in (SCANNER, low)] for ti in (60.0, None)
        )  # fmt: skip
        ratio = [
            float((a * b.conj()).sum().real / b.norm() ** 2)
            for a, b in zip(with_, without, strict=True)
        ]
        return ratio

    hard, adiabatic = change(), change(inversion=pulse)
    assert abs(adiabatic[1] - adiabatic[0]) < 0.35 * abs(hard[1] - hard[0])


def channels():
    y, x = torch.meshgrid(torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij")
    return torch.stack((torch.exp(1j * x) * (1 + 0.3 * y), torch.exp(-1j * x) * (1 - 0.3 * y))).to(
        torch.complex64
    )


def test_a_static_shim_is_the_sum_of_the_channels():
    m, weights = channels(), (0.5, 0.5j)
    total = 0.5 * m[0] + 0.5j * m[1]
    seq = sequence()
    shim = scan(seq, full=dataclasses.replace(COARSE, transmit=TransmitArray(m, weights)))
    # The size of the sum is the B1 of one channel; its phase is that of the magnetisation.
    phase = (total.conj() / total.abs())[None]
    one = dataclasses.replace(SCANNER, b1_scale=total.abs(), coil_maps=phase)
    assert apart(shim, scan(seq, scanner=one, full=COARSE)) < 1e-4


def test_a_waveform_per_channel_replaces_the_shim():
    from spectramr_io import _native

    m, weights, seq = channels(), (0.5, 0.3 - 0.2j), sequence()
    p = _native.sequence_pulses(seq.native)[0]
    wave = (p["re"] + 1j * p["im"])[:, None] * np.array(weights)
    shim, waves = (
        scan(seq, full=dataclasses.replace(COARSE, transmit=TransmitArray(m, weights, w)))
        for w in ((), (wave,))
    )
    assert apart(waves, shim) < 2e-3
    with pytest.raises(ValueError, match="waves"):
        scan(seq, full=dataclasses.replace(COARSE, transmit=TransmitArray(m, weights, (wave[1:],))))


def test_neighbouring_slices_disturb_each_other():
    def middle(slices, gap, order="interleaved"):
        kw = {"tr_ms": 300.0, "te_ms": 14.0, "dummies": 2, "slices": slices, "gap_mm": gap}
        seq = sequence("multislice_spin_echo", **kw, slice_order=order)
        lines = [
            i for i, s in enumerate(slice_of_readout(slices, order, slices * N)) if s == slices // 2
        ]
        return float(
            stack(
                seq,
                layered(20, slice_mm=1.25, t1=900.0),
                full=COARSE,
                lines=lines,
                min_amplitude=3e-3,
            ).norm()
        )

    alone, touching, distant = middle(1, 0.0), middle(3, 0.0), middle(3, 4.0)
    assert touching < 0.97 * alone
    assert touching < distant and distant > 0.97 * alone


def test_the_orders_of_the_slices():
    assert slice_sequence(5, "interleaved") == [0, 2, 4, 1, 3]
    assert slice_of_readout(3, "descending", 4) == [2, 1, 0, 2]
    with pytest.raises(ValueError, match="slice_order 'random'"):
        slice_sequence(3, "random")


def test_an_off_resonant_slice_is_bent():
    """Spins of frequency f are excited where ``gz z = -f``."""
    seq, gz = sequence(), 4.0 / 2e-3 / (SLICE * 1e-3)
    on = dataclasses.replace(SCANNER, b0_hz=-gz * 4e-3)
    z = np.arange(20) - 9.5

    def centre(scanner):
        # The signal is linear in the density, so one that grows with z gives the mean place.
        plain, graded = (
            stack(seq, [maps(slice_mm=1.0, scale=s) for s in scale], scanner, COARSE)
            for scale in (np.ones(20), 1.0 + z / 10)
        )
        return 10 * float((graded * plain.conj()).sum().real / plain.norm() ** 2) - 10

    assert centre(SCANNER) == pytest.approx(0.0, abs=0.1)
    assert centre(on) == pytest.approx(4.0, abs=0.1)


def test_a_moving_object_is_served():
    seq, shifted = sequence(), maps()
    shifted = dataclasses.replace(shifted, pd=torch.roll(shifted.pd, 1, 1))
    count = excitations(seq)
    # 10 mm are one pixel.
    shift = Motion(np.tile([10.0, 0.0, 0.0], (count, 1)), np.zeros((count, 3)))
    moved = dataclasses.replace(SCANNER, errors=ScannerErrors(motion=shift))
    assert apart(scan(seq, scanner=moved, full=COARSE), scan(seq, shifted, full=COARSE)) < 1e-4


def test_what_is_not_served_is_refused_by_name():
    seq = sequence()
    for errors, name in (
        (ScannerErrors(slice_profile="bloch"), "slice_profile"),
        (ScannerErrors(gradient_delay_us=(1.0, 0.0, 0.0)), "gradient_delay_us"),
        (ScannerErrors(eddy=((0.01, 5.0),)), "eddy"),
    ):
        with pytest.raises(ValueError, match=name):
            scan(seq, scanner=dataclasses.replace(SCANNER, errors=errors))
    with pytest.raises(ValueError, match="'tissues'"):
        scan(seq, method="tissues")
    with pytest.raises(ValueError, match="relaxation_bound"):
        scan(sequence("fast_spin_echo", **TSE), maps(t2=1.0))
    for bad in ({"tolerance": 0.0}, {"slice_bins": 0}, {"slice_extent": 0.5}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            FullPulses(**cast(Any, bad))
    with pytest.raises(ValueError, match="pulse_ms"):
        sequence(**GRE, excitation=slr_pulse("excitation", samples=100, duration_ms=3.0, tbw=4.0))


def test_the_record_holds_plain_values():
    full = FullPulses(transmit=TransmitArray(channels(), (1.0, 1j)))
    assert full.record["transmit_weights"] == (1.0, 1j)
    assert full.record["slice_bins"] == 45


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("family", ["gradient_echo", "fast_spin_echo"])
def test_cuda_plays_what_the_cpu_does(family):
    seq = sequence(family, **(GRE if family == "gradient_echo" else TSE), slice_offset_mm=4.0)
    b0 = torch.linspace(-80, 80, N * N).reshape(N, N)
    here = dataclasses.replace(SCANNER, b0_hz=b0)
    there = dataclasses.replace(SCANNER, b0_hz=b0.cuda())
    a = scan(seq, scanner=here, full=COARSE, offset_mm=4.0)
    b = scan(seq, on_cuda(maps()), there, COARSE, offset_mm=4.0)
    assert b.is_cuda and apart(b.cpu(), a) < 1e-4
