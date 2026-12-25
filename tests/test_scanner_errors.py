"""Gradient errors, motion, slice profile and fat suppression of the played twin, against closed
forms and independent sums. SIMULATED data."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from _error_problems import (
    FOV,
    HEAD,
    PULSE,
    RAMP,
    blob_maps,
    cells,
    dense,
    gradient_lines,
    relative,
    selective,
)
from _sequence_helpers import Builder, gradient_echo
from _twin_helpers import sequence, uniform_maps
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations, profile_scales, rotation
from spectramr_io.scanner_twin import play, scan

N = 16


def run(seq, maps, errors=None, scanner=HEAD, **kw):
    scanner = dataclasses.replace(scanner, errors=errors)
    return play(seq, maps, scanner, matrix=(N, N), noise_seed=kw.pop("noise_seed", None), **kw)


def still(t):
    return Motion(np.zeros((t, 3)), np.zeros((t, 3)))


def test_a_zero_error_object_changes_no_bit():
    seq = gradient_lines(N)
    maps = blob_maps(N)
    scanner = dataclasses.replace(HEAD, n_coils=2, coil_seed=3, b0_hz=15.0)
    want = run(seq, maps, scanner=scanner, noise_seed=4)
    zero = ScannerErrors(eddy=((0.0, 5.0),), motion=still(N))
    got = run(seq, maps, zero, scanner=scanner, noise_seed=4)
    assert torch.equal(got.signal, want.signal) and got.k_played is None
    spin = sequence(ny=N, nx=N)
    a = scan(spin, maps, scanner, noise_seed=4).kspace
    b = scan(spin, maps, dataclasses.replace(scanner, errors=zero), noise_seed=4).kspace
    assert torch.equal(a, b)


def test_the_layered_path_gives_the_plain_samples():
    seq, maps = gradient_lines(N), blob_maps(N)
    scanner = dataclasses.replace(HEAD, n_coils=2, coil_seed=3)
    want = run(seq, maps, scanner=scanner, noise_seed=4).signal
    got = run(seq, maps, ScannerErrors(fat_suppression=1e-12), scanner=scanner, noise_seed=4).signal
    assert relative(got, want) < 1e-6


def test_a_translation_gives_the_linear_phase_of_each_excitation():
    seq, maps = gradient_lines(N), blob_maps(N)
    assert excitations(seq) == N
    rng = np.random.default_rng(0)
    shift = np.zeros((N, 3))
    shift[:, :2] = rng.uniform(-6, 6, (N, 2))
    want = run(seq, maps)
    got = run(seq, maps, ScannerErrors(motion=Motion(shift, np.zeros((N, 3)))))
    d = np.repeat(shift * 1e-3, N, axis=0)
    phase = np.exp(-2j * math.pi * (want.k * d).sum(1))
    assert relative(got.signal[0], want.signal[0].numpy() * phase) < 2e-5
    assert relative(got.signal[0], want.signal[0].numpy() * phase.conj()) > 0.1
    np.testing.assert_array_equal(got.k, want.k)


def test_a_rotation_equals_the_scan_of_rotated_maps_under_a_field_that_stays():
    seq = gradient_lines(N)
    angle = 25.0
    rot = rotation((0.0, 0.0, angle))[:2, :2]
    y, x = np.meshgrid(cells(N), cells(N), indexing="ij")
    # A field and a coil linear in the scanner's coordinates, which interpolation keeps exact.
    b0 = torch.from_numpy((900.0 * x - 500.0 * y).astype(np.float32))
    coil = torch.from_numpy((1 + 3 * x + 2j * y).astype(np.complex64))[None]
    scanner = dataclasses.replace(HEAD, b0_hz=b0, coil_maps=coil)
    turn = np.tile([0.0, 0.0, angle], (N, 1))
    got = run(seq, blob_maps(N), ScannerErrors(motion=Motion(np.zeros((N, 3)), turn)), scanner)
    want = run(seq, blob_maps(N, rot), scanner=scanner)
    assert relative(got.signal, want.signal) < 1e-4
    back = run(seq, blob_maps(N, rot.T), scanner=scanner)
    assert relative(got.signal, back.signal) > 0.1


def test_coherences_carried_across_a_change_of_pose_match_single_spins():
    n, fov = N, FOV
    b = Builder()
    areas = [(1.5 / fov, -1.0 / fov), (0.5 / fov, 2.0 / fov), (-1.0 / fov, 0.5 / fov)]
    for gx, gy in areas:
        b.pulse(70.0)
        b.grad(1000, x=gx, y=gy)
        b.wait(9000 - PULSE)
    seq_text = b
    b.pulse(50.0)
    b.wait(1000)
    b.read(n, 20, fov)
    seq = seq_text.sequence()
    maps = blob_maps(n, t1=400.0, t2=200.0)
    hz = 40.0
    shift = np.array([[0, 0, 0], [9, -4, 0], [-5, 7, 0], [3, 3, 0]], float)
    turn = np.array([[0, 0, 0], [0, 0, 10], [0, 0, -15], [0, 0, 30]], float)
    y, x = np.meshgrid(cells(n), cells(n), indexing="ij")
    b0 = torch.from_numpy((600.0 * x + hz).astype(np.float32))
    got = run(seq, maps, ScannerErrors(motion=Motion(shift, turn)),
              dataclasses.replace(HEAD, b0_hz=b0), min_amplitude=0.0)  # fmt: skip

    home = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    m = np.tile([[0.0], [0.0], [1.0]], x.size) * maps.pd.numpy().ravel()
    m0 = m[2].copy()
    centre = [0.0, 0.0, 0.0]
    for p, flip in enumerate((70.0, 70.0, 70.0, 50.0)):
        r = rotation(turn[p]) @ home + shift[p, :, None] * 1e-3
        f = 600.0 * r[0] + hz
        c, s = math.cos(math.radians(flip)), math.sin(math.radians(flip))
        m = np.array([m[0], c * m[1] - s * m[2], s * m[1] + c * m[2]])
        xy = m[0] + 1j * m[1]
        if p < 3:
            tr = 10e-3
            phase = areas[p][0] * r[0] + areas[p][1] * r[1] + f * tr
            xy = xy * np.exp(-2j * math.pi * phase - tr / 0.2)
            m = np.array([xy.real, xy.imag, m0 + (m[2] - m0) * math.exp(-tr / 0.4)])
        else:
            t, k = got.t_s, got.k
            phase = k[:, :1] * r[0] + k[:, 1:2] * r[1] + np.outer(t, f)
            centre = (np.exp(-2j * math.pi * phase) @ xy) * np.exp(-t / 0.2) / (4 * n)
    # A pulse and an ADC of equal phase give a positive signal: a quarter turn from M_y.
    assert relative(got.signal[0], centre * 1j) < 1e-4


def test_a_gradient_delay_shifts_the_trajectory_by_gradient_times_delay():
    seq, maps = gradient_lines(N), blob_maps(N)
    delay = 3.0
    got = run(seq, maps, ScannerErrors(gradient_delay_us=(delay, 0.0, 0.0)))
    nominal = run(seq, maps)
    np.testing.assert_array_equal(got.k, nominal.k)
    grad = 1 / (FOV * 20e-6)  # Hz/m on the flat top
    np.testing.assert_allclose(got.k_played[:, 0] - got.k[:, 0], -grad * delay * 1e-6, rtol=1e-6)
    np.testing.assert_allclose(got.k_played[:, 1:], got.k[:, 1:], atol=1e-9)
    pd = maps.pd.numpy()[None].astype(float)
    ones = np.ones_like(pd)
    want = dense(got, n=N, pd=pd, t2_ms=30.0, flip=90.0, b1=ones, f_hz=0 * pd,
                 coils=ones[None].astype(complex), z_m=[0.0], dz_m=5e-3, weight=1.0)  # fmt: skip
    assert relative(got.signal, want) < 2e-4
    assert relative(got.signal, nominal.signal) > 0.02


def test_one_eddy_current_has_its_analytic_trajectory_error():
    seq, maps = gradient_lines(N), blob_maps(N)
    a, tau = 0.02, 0.7e-3
    got = run(seq, maps, ScannerErrors(eddy=((a, tau * 1e3),)))
    half = (N / 2 + 0.5 + RAMP / 20 / 2) / FOV
    read = 1 / (FOV * 20e-6)
    # The RF centre is 50 us into a 100 us pulse; prephaser, wait, readout.
    start, pre = 50e-6, 1000e-6
    flat = pre - 2 * RAMP * 1e-6
    amp = -half / (flat + RAMP * 1e-6)
    ro = start + pre + 2000e-6
    ramps = [(start, amp / 1e-4), (start + 1e-4 + flat, -amp / 1e-4),
             (ro, read / 1e-4), (ro + 1e-4 + N * 20e-6, -read / 1e-4)]  # fmt: skip

    def integral(t):
        """``int_0^t e`` of one ramp of 100 us and slope ``s`` from ``t0``."""
        total = 0.0
        for t0, s in ramps:
            d = 1e-4
            on = np.clip(t - t0, 0, d)
            after = np.clip(t - t0 - d, 0, None)
            total = total + s * tau * (on - tau * (1 - np.exp(-on / tau)))
            total = total + s * tau * (1 - math.exp(-d / tau)) * tau * (1 - np.exp(-after / tau))
        return total

    want = -a * integral(got.t_s[:N])
    error = got.k_played[:N, 0] - got.k[:N, 0]
    np.testing.assert_allclose(error, want, rtol=2e-3)
    assert np.abs(want).min() > 0.1  # cycles/m: the test sees the term


def test_merging_nearby_coherences_under_eddy_currents_keeps_the_signal():
    seq = gradient_echo(N, flip=30.0, tr=12000, te=4000, dummies=8)
    maps = blob_maps(N, t1=600.0, t2=60.0)
    exact, merged = (
        run(seq, maps, ScannerErrors(eddy=((0.01, 1.0),), eddy_merge_per_m=m)) for m in (1e-3, 0.05)
    )
    assert merged.states < exact.states
    assert relative(merged.signal, exact.signal) < 5e-3
    assert relative(exact.signal, run(seq, maps).signal) > 0.02


def test_fat_suppression_removes_that_share_of_fat_and_scan_serves_it():
    seq = sequence(ny=N, nx=N)
    maps = uniform_maps(N, N)
    maps.ppm[:, :N] = -3.4
    half = dataclasses.replace(maps, pd=maps.pd.clone())
    half.pd[:, :N] *= 0.3
    errors = ScannerErrors(fat_suppression=0.7)
    for fn in (
        lambda m, e: scan(seq, m, dataclasses.replace(HEAD, errors=e), noise_seed=None).kspace,
        lambda m, e: run(gradient_lines(N), m, e).signal,
    ):
        assert relative(fn(maps, errors), fn(half, None)) < 1e-6
        assert relative(fn(maps, errors), fn(maps, None)) > 0.05


def test_scan_refuses_what_its_closed_form_lacks_and_unknown_options_raise():
    seq, maps = sequence(ny=N, nx=N), uniform_maps(N, N)
    moved = Motion(np.ones((N, 3)), np.zeros((N, 3)))
    for errors, name in (
        (ScannerErrors(gradient_delay_us=(1, 0, 0)), "gradient_delay_us"),
        (ScannerErrors(eddy=((0.01, 1.0),)), "eddy"),
        (ScannerErrors(motion=moved), "motion"),
        (ScannerErrors(slice_profile="bloch"), "slice_profile"),
    ):
        with pytest.raises(ValueError, match=name):
            scan(seq, maps, dataclasses.replace(HEAD, errors=errors), noise_seed=None)
    with pytest.raises(ValueError, match="slice_profile"):
        ScannerErrors(slice_profile="gaussian")
    with pytest.raises(ValueError, match="no RF pulse"):
        run(gradient_lines(N), maps, ScannerErrors(slice_profile="bloch"))
    with pytest.raises(ValueError, match="one pose per excitation"):
        run(
            gradient_lines(N),
            maps,
            ScannerErrors(motion=Motion(np.eye(3) * [1, 1, 0], np.zeros((3, 3)))),
        )
    with pytest.raises(ValueError, match="out of its plane"):
        run(
            gradient_lines(N), maps, ScannerErrors(motion=Motion(np.ones((N, 3)), np.zeros((N, 3))))
        )


@pytest.mark.parametrize("flip", [20.0, 90.0])
def test_the_profile_of_a_rectangular_pulse_is_its_closed_form(flip):
    duration, gz = 1e-3, 1000 / 0.005
    seq = selective(N, flip, gz=gz)
    z = np.linspace(-9.0, 9.0, 37)
    f = gz * z * 1e-3
    small = profile_scales(seq, "small_tip", z)[:, 0]
    np.testing.assert_allclose(small, np.sinc(f * duration), atol=2e-3)
    omega = flip / 360 / duration
    total = np.hypot(omega, f)
    beta = omega / total * np.sin(math.pi * total * duration)
    exact = 2 * np.arcsin(beta) / math.radians(flip)
    np.testing.assert_allclose(profile_scales(seq, "bloch", z)[:, 0], exact, atol=2e-3)


def test_the_played_slice_integrates_the_profile():
    flip, gz = 90.0, 1000 / 0.005
    seq = selective(N, flip, gz=gz)
    maps = blob_maps(N, t1=1e4, t2=1e4)
    errors = ScannerErrors(slice_profile="bloch", slice_bins=31)
    got = run(seq, maps, errors).signal[0]
    base = run(seq, maps).signal[0]
    width = 3.0 * maps.slice_mm
    z = (np.arange(31) + 0.5) * width / 31 - width / 2
    ratio = profile_scales(seq, "bloch", z)[:, 0]
    want = (np.sin(math.radians(flip) * ratio) * (width / 31) / maps.slice_mm).sum()
    centre = N // 2
    assert abs(complex(got[centre] / base[centre]) - want) < 2e-3, want
    assert abs(want - 1) > 0.02
