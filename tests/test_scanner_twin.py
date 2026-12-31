"""``spectramr_io.scanner_twin.scan`` against closed forms built here (contract 3.3)."""

import numpy as np
import pytest
import torch
from _twin_helpers import image, sequence, uniform_maps
from spectramr_io import _native
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed_slice import _pixels_of
from spectramr_io.scanner_twin import ScannerCondition, object_coils, scan

UNIT = ScannerCondition(3.0, n_coils=1, coil_seed=None)


def _steady(pd, t1, t2, adc, b, tr, te):
    e = lambda t: np.exp(-t / t1)  # noqa: E731
    return pd * (1 - 2 * e(tr - te / 2) + e(tr)) * np.exp(-te / t2) * np.exp(-b * adc)


def _readout_decay(n, dwell=20e-6, t2=80e-3):
    return np.exp(-(np.arange(n) - n // 2) * dwell / t2)


def _scan(seq, maps, scanner=UNIT, **kw):
    kw.setdefault("noise_seed", None)
    return scan(seq, maps, scanner, **kw)


@pytest.mark.parametrize("b", [0.0, 500.0, 1000.0])
def test_uniform_object_gives_the_steady_state_signal_and_b_decay(b):
    seq = sequence(b_value=b)
    got = _scan(seq, uniform_maps(8, 8))
    assert got.kspace.shape == (1, 8, 8) and got.simulated and got.method == "separable"
    assert got.line_index.tolist() == list(range(8))
    assert got.b_value == pytest.approx(b, rel=5e-3, abs=2)
    want = _steady(0.7, 800, 80, 1e-3, got.b_value, 4000, 90)
    np.testing.assert_allclose(image(got.kspace)[0], want, rtol=1e-5)


def test_a_point_object_is_a_phase_ramp_with_the_right_sign_and_axes():
    maps = uniform_maps(16, 16, pd=0.0)
    j, i = 7, 25  # (y, x) cell: distinct offsets so that swapped axes fail
    maps.pd[j, i] = 1.0
    got = _scan(sequence(ny=16, nx=16), maps).kspace[0].numpy()
    y, x = (np.array([j, i]) + 0.5) / 2 - 8 - 0.5  # in pixels
    k = np.arange(16) - 8
    want = np.exp(-2j * np.pi * (k[:, None] * y + k[None, :] * x) / 16)
    s = _steady(1.0, 800, 80, 1e-3, _scan(sequence(ny=16, nx=16), maps).b_value, 4000, 90)
    np.testing.assert_allclose(np.angle(got * want.conj()), 0, atol=1e-4)
    np.testing.assert_allclose(np.abs(got) / _readout_decay(16), s / (4 * 16), rtol=1e-4)


def test_a_rectangle_of_whole_cells_is_the_product_of_discrete_sums():
    maps = uniform_maps(16, 16, pd=0.0)
    maps.pd[4:13, 9:30] = 1.0
    got = _scan(sequence(ny=16, nx=16), maps)
    k = np.arange(16) - 8
    axis = lambda lo, hi: np.exp(  # noqa: E731
        -2j * np.pi * np.outer(k, (np.arange(lo, hi) + 0.5) / 2 - 8.5) / 16
    ).sum(1)
    s = _steady(1.0, 800, 80, 1e-3, got.b_value, 4000, 90)
    want = s * np.outer(axis(4, 13), axis(9, 30)) / (4 * 16) * _readout_decay(16)
    np.testing.assert_allclose(got.kspace[0].numpy(), want, atol=1e-4 * np.abs(want).max())


def test_off_resonance_and_fat_shift_along_the_readout():
    nx, dwell = 16, 20e-6
    seq = sequence(ny=16, nx=nx)
    maps = uniform_maps(16, 16, pd=0.0, t2=1e9)
    maps.pd[10:14, 12:16] = 1.0
    still = np.abs(image(_scan(seq, maps).kspace))[0]
    f = 2 / (nx * dwell)  # two pixels per this offset
    off = ScannerCondition(3.0, n_coils=1, coil_seed=None, b0_hz=f)
    moved = np.abs(image(_scan(seq, maps, off).kspace))[0]
    np.testing.assert_allclose(moved, np.roll(still, 2, axis=1), atol=1e-5)
    fat = uniform_maps(16, 16, pd=0.0, t2=1e9, ppm=-3.4)
    fat.pd[10:14, 12:16] = 1.0
    ratio = _scan(seq, fat).kspace[0] / _scan(seq, maps).kspace[0]
    hz = -3.4 * 42.577 * 3.0
    slope = np.angle(ratio[8, 9] / ratio[8, 8])
    assert slope / (-2 * np.pi / nx) == pytest.approx(hz * nx * dwell, abs=0.02)


def test_b1_and_a_short_tr_follow_the_recursion():
    tr, te, t1, b1 = 600.0, 30.0, 900.0, 0.8
    seq = sequence(tr_ms=tr, te_ms=te)
    got = _scan(
        seq, uniform_maps(8, 8, t1=t1), ScannerCondition(3.0, 1, coil_seed=None, b1_scale=b1)
    )
    a, r, mz = np.radians(90 * b1), np.radians(180 * b1), 1.0
    for _ in range(12):  # 4 dummies and 8 lines
        used = mz
        mz = 1 + (mz * np.cos(a) - 1) * np.exp(-te / 2 / t1)
        mz = 1 + (mz * np.cos(r) - 1) * np.exp(-(tr - te / 2) / t1)
    want = 0.7 * abs(used * np.sin(a)) * np.sin(r / 2) ** 2 * np.exp(-te / 80)
    want *= np.exp(-got.b_value * 1e-3)
    np.testing.assert_allclose(np.abs(image(got.kspace))[0], want, rtol=2e-4)


def test_separable_and_direct_agree_and_auto_picks_direct_when_lines_differ():
    seq = sequence(ny=32, nx=32)
    maps = uniform_maps(32, 32)
    maps.pd = torch.rand(64, 64, generator=torch.Generator().manual_seed(1))
    scanner = ScannerCondition(3.0, 4, coil_seed=5, b0_hz=25.0)
    a = _scan(seq, maps, scanner, method="separable").kspace
    b = _scan(seq, maps, scanner, method="direct").kspace
    assert (a - b).abs().max() <= 1e-4 * b.abs().max()
    short = sequence(tr_ms=300.0, te_ms=20.0, dummies=0)
    assert _scan(short, uniform_maps(8, 8, t1=1500)).method == "direct"
    with pytest.raises(ValueError, match="method"):
        _scan(seq, maps, method="fast")


def test_the_coils_of_a_session_are_made_once_and_belong_to_the_caller(monkeypatch):
    made, entry = [], _native.scanner_coil_maps
    monkeypatch.setattr(_native, "scanner_coil_maps", lambda *a: made.append(a) or entry(*a))
    maps, scanner = uniform_maps(14, 14), ScannerCondition(3.0, 3, coil_seed=771)
    first = object_coils(scanner, maps, (14, 14))
    kept = first.clone()
    first.zero_()
    assert torch.equal(object_coils(scanner, maps, (14, 14)), kept) and len(made) == 1
    for _ in range(2):  # the pixels of a scan with a slice profile, another set of the same coils
        assert _pixels_of(scanner, maps, (14, 14), 2, None).shape == (3, 14, 14)
    assert len(made) == 2
    other = object_coils(ScannerCondition(3.0, 3, coil_seed=772), maps, (14, 14))
    assert len(made) == 3 and not torch.equal(other, kept)


def test_coil_maps_are_unit_rss_and_an_undersampled_file_is_rows_of_the_full_one():
    maps = uniform_maps(16, 16)
    scanner = ScannerCondition(3.0, 4, coil_seed=7)
    full = _scan(sequence(ny=16, nx=16), maps, scanner, noise_seed=11)
    lines = [1, 7, 8, 9, 14]
    under = _scan(sequence(ny=16, nx=16, lines=lines), maps, scanner, noise_seed=11)
    assert under.line_index.tolist() == lines and under.method == full.method
    assert torch.equal(under.kspace, full.kspace[:, lines])
    rss = full.coil_maps.abs().square().sum(0)
    torch.testing.assert_close(rss, torch.ones_like(rss))
    assert full.coil_maps.shape == (4, 16, 16)
    other = _scan(sequence(ny=16, nx=16), maps, ScannerCondition(3.0, 4, coil_seed=8))
    assert not torch.equal(other.coil_maps, full.coil_maps)


def test_noise_has_the_stated_variance_and_is_independent():
    ny, nx = 128, 256
    maps = uniform_maps(ny, nx, pd=0.0)
    seq = sequence(ny=ny, nx=nx, dwell_us=20.0, dummies=0, te_ms=90.0)
    scanner = ScannerCondition(1.5, 4, coil_seed=None, snr0=12.0, noise_crossover_t=0.0)
    maps.field_t = 1.5
    got = _scan(seq, maps, scanner, noise_seed=3)
    voxel = (224 / ny) * (224 / nx) * 5.0
    std = 1 / (12.0 * 0.5 * voxel * np.sqrt(ny * nx * 20e-6))
    assert got.noise_std == pytest.approx(std, rel=1e-12)
    z = torch.view_as_real(got.kspace).double().numpy().reshape(4, -1, 2)
    assert z.size > 1e5
    assert z.var() == pytest.approx(std**2, rel=0.02)
    cols = np.stack([z[c, :, p] for c in range(4) for p in range(2)])
    corr = np.corrcoef(cols)
    assert np.abs(corr - np.eye(8)).max() < 0.02
    assert abs(np.corrcoef(cols[0][:-1], cols[0][1:])[0, 1]) < 0.02
    again = _scan(seq, maps, scanner, noise_seed=3)
    assert torch.equal(again.kspace, got.kspace)


def test_snr_falls_faster_with_the_field_where_the_coil_makes_the_noise():
    def snr(field, **kw):
        maps = uniform_maps(16, 16)
        maps.field_t = field
        scanner = ScannerCondition(field, 1, coil_seed=None, **kw)
        return 1 / _scan(sequence(ny=16, nx=16), maps, scanner).noise_std

    exponent = lambda a, b, **kw: np.log(snr(b, **kw) / snr(a, **kw)) / np.log(b / a)  # noqa: E731
    assert exponent(0.006, 0.012) == pytest.approx(1.75, abs=0.01)
    assert exponent(7.0, 11.7) == pytest.approx(1.0, abs=0.02)
    assert exponent(0.006, 11.7, noise_crossover_t=0.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="noise_crossover_t"):
        snr(3.0, noise_crossover_t=-1.0)


def test_one_and_four_threads_give_the_same_bits():
    seq = sequence(ny=32, nx=32, b_value=500.0)
    maps = uniform_maps(32, 32)
    scanner = ScannerCondition(3.0, 4, coil_seed=1)
    for method in ("separable", "direct"):
        a = _scan(seq, maps, scanner, noise_seed=2, method=method, threads=1)
        b = _scan(seq, maps, scanner, noise_seed=2, method=method, threads=4)
        assert torch.equal(a.kspace, b.kspace)


def _bad_maps(**kw):
    m = uniform_maps(8, 8)
    for k, v in kw.items():
        setattr(m, k, v)
    return m


@pytest.mark.parametrize(
    ("maps", "kw", "match"),
    [
        (_bad_maps(field_t=1.5), {}, "field_t"),
        (_bad_maps(adc_known=False), {"b_value": 1000.0}, "adc_known"),
        (_bad_maps(fov_mm=(200.0, 224.0)), {}, "field of view"),
        (uniform_maps(10, 10), {}, "grid"),
        (_bad_maps(t2_ms=torch.zeros(16, 16)), {}, "t2_ms"),
        (_bad_maps(pd=torch.full((16, 16), float("nan"))), {}, "non-finite"),
    ],
)
def test_the_scan_refuses_by_name(maps, kw, match):
    with pytest.raises(ValueError, match=match):
        _scan(sequence(**kw), maps)


def test_a_missing_crusher_and_a_gradient_tensor_are_refused():
    from _twin_helpers import protocol
    from spectramr_io.pulseq import write_spin_echo

    text = write_spin_echo(protocol())
    text = text[: text.index("\n[SIGNATURE]")]
    traps = text.split("[TRAP]\n")[1].split("\n\n")[0].splitlines()
    crush = max(traps, key=lambda t: abs(float(t.split()[1]) * sum(map(float, t.split()[2:4]))))
    ident = crush.split()[0]
    small = text.replace(crush, f"{ident} 1000 {' '.join(crush.split()[2:])}")
    with pytest.raises(ValueError, match="crusher|spoiler|grid"):
        _scan(read_pulseq(small.encode()), uniform_maps(8, 8))
    maps = uniform_maps(8, 8)
    maps.pd.requires_grad_(True)
    with pytest.raises(ValueError, match="grad"):
        _scan(sequence(), maps)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("method", ["separable", "direct"])
def test_cuda_scans_what_the_cpu_scans(method):
    from spectramr_io import gpu

    if not gpu.available():
        pytest.skip("spectramr_io was built without --features cuda")
    seq = sequence(ny=32, nx=32, b_value=1000.0)
    maps = uniform_maps(32, 32)
    maps.pd = torch.rand(64, 64, generator=torch.Generator().manual_seed(1))
    scanner = ScannerCondition(3.0, 4, coil_seed=5, b0_hz=25.0, b1_scale=0.95)
    host = _scan(seq, maps, scanner, noise_seed=4, method=method)
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).cuda())
    dev = _scan(seq, maps, scanner, noise_seed=4, method=method)
    assert dev.kspace.is_cuda and dev.method == host.method
    assert (dev.kspace.cpu() - host.kspace).abs().max() <= 1e-4 * host.kspace.abs().max()
    assert torch.equal(dev.line_index.cpu(), host.line_index)
    with pytest.raises(ValueError, match="threads"):
        _scan(seq, maps, scanner, threads=2)


def test_snr0_is_the_snr_at_the_field_it_was_measured_at():
    seq = sequence(ny=16, nx=16)

    def std(field_t, **kw):
        maps = uniform_maps(16, 16, field_t=field_t)
        condition = ScannerCondition(field_t=field_t, n_coils=1, coil_seed=None, **kw)
        return _scan(seq, maps, condition).noise_std

    # At the field of the measurement no scaling is left, whatever the crossover.
    plain = std(3.0, snr0=0.7)
    for crossover in (0.25, 0.5, 1.0):
        low = std(0.0466, snr0=0.7, snr0_field_t=0.0466, noise_crossover_t=crossover)
        assert low == pytest.approx(plain, rel=1e-12)
    assert std(0.0466, snr0=0.7) > 100 * plain
    with pytest.raises(ValueError, match="snr0_field_t"):
        std(0.0466, snr0_field_t=0.0)


@pytest.mark.parametrize("matrix", [(32, 32), (16, 32), (5, 8), (0, 8)])
def test_seeded_coils_refuse_a_matrix_that_does_not_divide_the_object_grid(matrix):
    maps = uniform_maps(8, 8)
    with pytest.raises(ValueError, match="whole oversampling"):
        object_coils(ScannerCondition(3.0, 2, coil_seed=1), maps, matrix)
    fine = object_coils(ScannerCondition(3.0, 2, coil_seed=1), maps, (16, 16))
    assert bool(torch.isfinite(torch.view_as_real(fine)).all())
