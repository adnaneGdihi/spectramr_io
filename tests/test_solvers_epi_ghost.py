"""``epi_ghost`` against planted odd/even phases and a float64 NumPy and SciPy reference, on the
host and, where there is one, the device."""

from math import comb

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import along_readout, epi_ghost, m4raw, rel, synthetic
from spectramr_io import solvers
from test_solvers_fit_lm import DEVICES

optimize = pytest.importorskip("scipy.optimize")

OFFSET = np.array([0.9, -0.5, 0.3, 1.2])
SLOPE = np.array([0.02, -0.21, 0.3, -0.004])  # 0.3 rad/px wraps more than once across 48 columns


def c64(x, device="cpu"):
    return torch.from_numpy(np.ascontiguousarray(x, np.complex64)).to(device)


def solve(k, reference, device="cpu", threads=None, **arrays):
    arrays = {n: torch.as_tensor(np.asarray(v, np.float32)).to(device) for n, v in arrays.items()}
    arrays["reference"] = c64(reference, device)
    threads = {} if device == "cuda" else {"threads": threads or 1}
    r = solvers.solve("epi_ghost", c64(k, device), arrays=arrays, **threads)
    return {n: v.cpu().numpy() for n, v in r.outputs.items()}


def clean(items=1, coils=4, h=32, w=48, seed=0):
    return synthetic(items=items, coils=coils, h=h, w=w, seed=seed)[0].numpy().astype(np.complex128)


def peak_error(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("slope", [np.zeros(4), SLOPE], ids=["constant", "linear"])
def test_recovers_planted_phase(device, slope):
    k = clean(items=2)
    ghosted, reference = epi_ghost(k, OFFSET, slope)
    r = solve(ghosted, reference, device)
    assert (r["valid"] == 1).all()
    assert np.abs(r["phase_offset"] - OFFSET).max() <= 1e-5
    assert np.abs(r["phase_slope"] - slope).max() <= 1e-6
    assert r["residual"].max() <= 1e-3
    assert peak_error(ghosted, k) > 0.05, "no ghost was planted"
    assert peak_error(r["kspace"], k) <= 1e-5


def reference_fit(reference, start):
    """``(a, b)`` of one coil's lines ``(L, W)`` by SciPy on ``sqrt(w) arg(z exp(-i(a + bx)))``."""
    hybrid = along_readout(reference, np.fft.ifft)
    # Binomial line weights: the same mean echo time for both polarities.
    n = len(hybrid) - 1
    lines = hybrid * np.array([comb(n, k) for k in range(n + 1)])[:, None]
    z = lines[0::2].sum(0).conj() * lines[1::2].sum(0)
    x = np.arange(z.size) - z.size // 2

    def res(p):
        return np.sqrt(np.abs(z)) * np.angle(z * np.exp(-1j * (p[0] + p[1] * x)))

    return optimize.least_squares(res, start, xtol=1e-14, ftol=1e-14, gtol=1e-14).x


def test_noisy_fit_is_scipy_least_squares():
    k = clean()
    ghosted, reference = epi_ghost(k, OFFSET, SLOPE, lines=4)
    rng = np.random.default_rng(1)
    # Small enough that no weighted column sits at the wrap of its residual, where the one
    # linearisation and an iterated least squares part.
    noise = 5e-4 * np.abs(reference).max()
    reference = reference + noise * (
        rng.standard_normal(reference.shape) + 1j * rng.standard_normal(reference.shape)
    )
    reference = reference.astype(np.complex64)
    r = solve(ghosted, reference)
    for c in range(4):
        a, b = reference_fit(reference[0, 0, c].astype(np.complex128), (OFFSET[c], SLOPE[c]))
        assert abs(r["phase_offset"][0, 0, c] - a) <= 1e-5, c
        # One step from the spectrum's peak: a column of no weight may sit a turn off there.
        assert abs(r["phase_slope"][0, 0, c] - b) <= 3e-6, c
    pol = np.where(np.arange(32) % 2, -1.0, 1.0)
    phi = r["phase_offset"][0, 0, :, None] + r["phase_slope"][0, 0, :, None] * (np.arange(48) - 24)
    hybrid = along_readout(ghosted[0], np.fft.ifft) * np.exp(
        -1j * (pol < 0)[None, :, None] * phi[:, None]
    )
    assert peak_error(r["kspace"][0], along_readout(hybrid, np.fft.fft)) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_segments_and_polarities(device):
    k = clean(items=2)
    offset = np.stack([OFFSET, -0.5 * OFFSET])
    slope = np.stack([SLOPE, 0.3 * SLOPE])
    segment = (np.arange(32) // 2) % 2
    polarity = np.where(segment % 2, -1.0, 1.0) * np.where(np.arange(32) % 2, -1.0, 1.0)
    ghosted, reference = epi_ghost(k, offset, slope, polarity=polarity, segment=segment)
    order = [1, 0, 1]  # the reference lines the other way round: -, +, -
    r = solve(
        ghosted,
        reference[..., order, :],
        device,
        polarity=polarity,
        segment=segment,
        reference_polarity=[-1, 1, -1],
    )
    assert r["phase_offset"].shape == (2, 2, 4)
    assert np.abs(r["phase_offset"] - offset).max() <= 1e-5
    assert peak_error(r["kspace"], k) <= 1e-5


def test_a_coil_without_signal_is_left_alone():
    k = clean()
    k[:, 2] = 0
    ghosted, reference = epi_ghost(k, OFFSET, SLOPE)
    ghosted[:, 2] = 1 + 1j  # data the dead reference says nothing about
    r = solve(ghosted, reference)
    assert r["valid"][0, 0].tolist() == [1, 1, 0, 1]
    assert np.isnan(r["phase_offset"][0, 0, 2])
    assert peak_error(r["kspace"][0, 2], ghosted[0, 2]) <= 1e-6
    assert peak_error(r["kspace"][0, 0], k[0, 0]) <= 1e-5


@pytest.mark.parametrize("factor", [1e-6, 1e6])
def test_scale_does_not_matter(factor):
    ghosted, reference = epi_ghost(clean(), OFFSET, SLOPE)
    one = solve(ghosted, reference)
    other = solve(ghosted * factor, reference * factor)
    assert np.abs(one["phase_offset"] - other["phase_offset"]).max() <= 1e-5
    assert peak_error(other["kspace"] / factor, one["kspace"]) <= 1e-5


def test_items_and_threads_do_not_matter():
    k = clean(items=3)
    pairs = [epi_ghost(k[i : i + 1], OFFSET * (i + 1) / 3, SLOPE) for i in range(3)]
    ghosted = np.concatenate([p[0] for p in pairs])
    reference = np.concatenate([p[1] for p in pairs])
    one, eight = (solve(ghosted, reference, threads=t) for t in (1, 8))
    for name, v in one.items():
        assert v.tobytes() == eight[name].tobytes(), name
    for i in range(3):
        alone = solve(ghosted[i : i + 1], reference[i : i + 1])
        for name, v in alone.items():
            assert v.tobytes() == one[name][i : i + 1].tobytes(), (i, name)


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_cuda_is_the_host():
    k = clean(items=3, h=64, w=96)
    ghosted, reference = epi_ghost(k, OFFSET, SLOPE)
    rng = np.random.default_rng(2)
    reference = reference + 1e-3 * np.abs(reference).max() * rng.standard_normal(reference.shape)
    host, dev = (solve(ghosted, reference, d) for d in ("cpu", "cuda"))
    for name, v in host.items():
        assert np.abs(dev[name] - v).max() <= 1e-5 * np.abs(v).max(), name


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reference": None}, "requires the array reference.*readouts without phase encoding"),
        ({"reference_polarity": [1, 1, 1]}, "each polarity"),
        ({"reference_polarity": [1, 1, -1]}, "mean echo time"),
        ({"polarity": [0.5] * 32}, "polarity holds 0.5"),
        ({"segment": [1] * 32}, "segment holds 1"),
    ],
    ids=["no_reference", "one_polarity", "unbalanced", "polarity_value", "segment_value"],
)
def test_refusals(change, message):
    ghosted, reference = epi_ghost(clean(), OFFSET, SLOPE)
    arrays = {"reference": c64(reference)}
    for name, v in change.items():
        if v is None:
            del arrays[name]
        else:
            arrays[name] = torch.tensor(v, dtype=torch.float32)
    with pytest.raises(ValueError, match=message):
        solvers.solve("epi_ghost", c64(ghosted), arrays=arrays)


def test_segments_need_the_segment_array():
    ghosted, reference = epi_ghost(clean(), OFFSET, SLOPE)
    two = np.concatenate([reference, reference], axis=1)
    with pytest.raises(ValueError, match="need the array segment"):
        solve(ghosted, two)


def test_m4raw_with_a_simulated_ghost():
    k = m4raw()[0].numpy().astype(np.complex128)
    offset, slope = np.array([0.6, 0.7, 0.65, 0.55]), np.full(4, 0.008)
    ghosted, reference = epi_ghost(k, offset, slope)
    r = solve(ghosted, reference, threads=8)
    before, after = rel(c64(ghosted), c64(k)), rel(torch.from_numpy(r["kspace"]), c64(k))
    print(f"m4raw ghost: {before:.3e} -> {after:.3e}")
    assert before > 0.1
    assert after <= 1e-4
    assert np.abs(r["phase_offset"] - offset).max() <= 1e-3


# ---- echoes from per-line phases, compared as images ----

H, W = 32, 64


def smooth_problem():
    """An ellipse seen by four smooth real maps: ``(image, maps, coil hybrid (C, ky, x))``."""
    x, y = np.arange(W) - W // 2, np.arange(H) - H // 2
    image = ((y[:, None] / 12.0) ** 2 + (x / 24.0) ** 2 < 1).astype(np.float64)
    at = ((-12, -20), (-12, 20), (12, -20), (12, 20))
    maps = np.stack([np.exp(-((y[:, None] - a) ** 2 + (x - b) ** 2) / 900.0) for a, b in at])
    shifted = np.fft.ifftshift(maps * image, -2)
    return image, maps, np.fft.fftshift(np.fft.fft(shifted, axis=-2, norm="ortho"), -2)


def along(a, axis=-1, inverse=False):
    f = np.fft.ifft if inverse else np.fft.fft
    return np.fft.fftshift(f(np.fft.ifftshift(a, axis), axis=axis, norm="ortho"), axis)


def acquire(offset, slope=0.0, lines=3, esp=0.0):
    """``offset (S, C)`` and ``slope``: the phase of the negative against the positive lines, put on
    the negative ones; segment ``s`` holds the lines with ``(row // 2) % S == s``. ``esp``: the
    off-resonance phase between reference lines."""
    offset = np.atleast_2d(offset)
    _, _, hybrid = smooth_problem()
    segment = (np.arange(H) // 2) % len(offset)
    phase = offset[..., None] + slope * (np.arange(W) - W // 2)  # (S, C, W)
    k = hybrid.copy()
    for row in range(1, H, 2):
        k[:, row] *= np.exp(1j * phase[segment[row]])
    line = hybrid[:, H // 2]
    reference = [
        np.stack([line * np.exp(1j * (esp * e + (p if e % 2 else 0))) for e in range(lines)], 1)
        for p in phase
    ]
    return along(k), along(np.stack(reference)), segment


def corrected(device, offset, slope=0.0, **how):
    k, reference, segment = acquire(offset, slope, **how)
    arrays = {"segment": segment} if len(reference) > 1 else {}
    r = solve(k[None], reference, device, **arrays)
    return along(along(r["kspace"][0], -1, True), -2, True), r


def image_errors(got):
    """Root-sum-of-squares and matched-combination magnitude errors against the planted object."""
    image, maps, _ = smooth_problem()
    rss = np.sqrt((np.abs(got) ** 2).sum(0)) - np.sqrt((maps**2).sum(0)) * image
    matched = np.abs((maps * got).sum(0) / (maps**2).sum(0)) - image
    norm = np.linalg.norm(image)
    return np.linalg.norm(rss) / np.linalg.norm(maps * image), np.linalg.norm(matched) / norm


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("offsets", [(3.0, 3.1), (3.1, 3.2), (-3.2, -3.1)])
def test_segments_about_pi_keep_one_sign(device, offsets):
    got, r = corrected(device, [[a] * 4 for a in offsets], 0.01)
    step = r["phase_offset"][0, 1] - r["phase_offset"][0, 0]
    np.testing.assert_allclose(np.angle(np.exp(1j * step)), offsets[1] - offsets[0], atol=1e-4)
    assert max(image_errors(got)) < 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("slope", [0.1, 0.2, 0.3])
def test_coils_keep_one_sign_at_a_steep_slope(device, slope):
    offset = np.array([0.55, 0.6, 0.65, 0.7])
    got, r = corrected(device, offset, slope)
    np.testing.assert_allclose(r["phase_offset"][0, 0], offset, atol=1e-4)
    assert max(image_errors(got)) < 0.05


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lines", [3, 4, 5])
def test_off_resonance_is_no_ghost(device, lines):
    """50 Hz at an echo spacing of 0.5 ms and no ghost: nothing is to be corrected."""
    got, r = corrected(device, np.zeros(4), lines=lines, esp=2 * np.pi * 50 * 0.5e-3)
    assert np.abs(r["phase_offset"]).max() < 2e-3
    assert max(image_errors(got)) < 2e-3


@pytest.mark.parametrize("device", DEVICES)
def test_a_reference_without_signal_is_no_signal(device):
    k, reference, _ = acquire([[0.6] * 4], 0.01)
    arrays = {"reference": c64(np.stack([reference, 0 * reference]), device)}
    r = solvers.solve("epi_ghost", c64(np.stack([k, k]), device), arrays=arrays)
    assert r.status() == ["converged", "no_signal"]
    out = r.outputs["kspace"].cpu().numpy()
    assert np.abs(out[0]).max() > 0 and not out[1].any()
    assert not r.outputs["valid"][1].any()


def clean_images():
    return along(along(acquire(np.zeros((1, 4)))[0], -1, True), -2, True)


@pytest.mark.parametrize("device", DEVICES)
def test_offsets_about_pi_give_the_same_complex_image(device):
    """``exp(i phi)`` does not care about 2 pi: no volume of a series comes out with the other
    sign, at offsets on both sides of pi or at pi with noise."""
    want = clean_images()
    for a in (np.pi - 0.003, np.pi + 0.003):
        got, _ = corrected(device, [[a] * 4], 0.01)
        assert np.abs(got - want).max() <= 1e-4 * np.abs(want).max()
    k, reference, _ = acquire([[np.pi] * 4], 0.01)
    rng = np.random.default_rng(3)
    for _ in range(8):
        noise = rng.standard_normal((2, *reference.shape))
        noisy = reference + 2e-3 * np.abs(reference).max() * (noise[0] + 1j * noise[1])
        got = along(along(solve(k[None], noisy, device)["kspace"][0], -1, True), -2, True)
        assert np.linalg.norm(got - want) <= 0.05 * np.linalg.norm(want)


@pytest.mark.parametrize("device", DEVICES)
def test_the_fit_at_low_snr_is_near_the_weighted_fit_s_own_error(device):
    """Noise of 0.2 of the reference's peak. The bound is three times the standard error of the
    slope of the weighted fit, from the noise and the clean lines: that error is first order, and
    the columns of low SNR add to it. A start from the column steps gives twelve times."""
    items, level, offset, slope = 256, 0.2, 0.6, 0.05
    k, reference, _ = acquire([[offset] * 4], slope)
    sigma = level * np.abs(reference).max()
    rng = np.random.default_rng(4)
    noise = rng.standard_normal((2, items, *reference.shape))
    noisy = reference + sigma / np.sqrt(2) * (noise[0] + 1j * noise[1])
    r = solve(np.broadcast_to(k, (items, *k.shape)), noisy, device, threads=8)
    hybrid = along(reference, -1, True)[0]  # (C, L, w)
    positive, negative = (hybrid[:, 0] + hybrid[:, 2]) * 0.25, hybrid[:, 1] * 0.5
    weight = np.abs(positive * negative)
    x = np.arange(W) - W // 2
    s0, sx, sxx = ((weight * x**n).sum(-1, keepdims=True) for n in (0, 1, 2))
    coefficient = weight * (s0 * x - sx) / (s0 * sxx - sx**2)
    # Lines 0 and 2 are averaged: half the variance of one.
    phase = sigma**2 / 2 * (0.5 / np.abs(hybrid[:, 0]) ** 2 + 1 / np.abs(negative / 0.5) ** 2)
    error = np.sqrt((coefficient**2 * np.minimum(phase, np.pi**2 / 3)).sum(-1))
    rms = np.sqrt(((r["phase_slope"][:, 0] - slope) ** 2).mean(0))
    print(f"slope rms {rms.round(4)}, standard error {error.round(4)}")
    assert (rms <= 3 * error).all()


@pytest.mark.parametrize("device", DEVICES)
def test_a_segment_without_signal_is_a_breakdown(device):
    k, reference, segment = acquire([[0.6] * 4, [0.6] * 4], 0.01)
    half, negative, positive = (reference.copy() for _ in range(3))
    half[1] = 0
    negative[1, :, 1::2] = 0  # the lines of one polarity alone
    positive[1, :, 0::2] = 0
    coil = reference.copy()
    coil[1, 0] = 0  # the other coils of the segment are corrected
    cases = [reference, half, negative, positive, coil, 0 * reference]
    arrays = {
        "reference": c64(np.stack(cases), device),
        "segment": torch.from_numpy(segment.astype(np.float32)).to(device),
    }
    r = solvers.solve("epi_ghost", c64(np.stack([k] * len(cases)), device), arrays=arrays)
    broken = ["breakdown"] * 3
    assert r.status() == ["converged", *broken, "converged", "no_signal"]
    valid = r.outputs["valid"]
    assert valid[1:4, 1].max() == 0 and valid[1:4, 0].min() == 1
