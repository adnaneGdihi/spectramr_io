"""The radial and spiral families: the k-space the reader reports against the design, the limits on
the file's own samples, and a phantom played by the twin and gridded back. SIMULATED data."""

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from _twin_helpers import Maps, image
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_encoding import encode, is_cartesian, played_kspace
from spectramr_io.sequence_library import write_sequence
from spectramr_io.sequence_trajectories import spiral_gradient

nat = pytest.importorskip("spectramr_io")

N, FOV = 32, 224.0
GEOMETRY = {"matrix": (N, N), "fov_mm": (FOV, FOV), "slice_mm": 5.0}
GAMMA = 42.576e6
DWELL = 4e-6
COMMON = {"tr_ms": 60.0, "flip_deg": 30.0, "dummies": 3}
OPTIONS = {
    "full": ("radial", {"te_ms": 4.0}),
    "golden": ("radial", {"te_ms": 4.0, "golden_angle": True}),
    "half": ("radial", {"te_ms": 2.2, "half_spokes": True}),
    "spiral": ("spiral", {"te_ms": 3.0, "interleaves": 8, "dwell_us": DWELL * 1e6}),
}
#: MD5 of the files that the two families of 0.1.1 wrote.
BYTES = {
    "full": "7b80fdb67b47b7b361c3f38e3a1798cd",
    "golden": "4e24440461f79c0e889c43d021180001",
    "half": "06b1350ddafbf9a84a4ecc493c8d44d6",
    "spiral": "2eae643ec24297e01bb4447f762f82f7",
}


def written(name, **more):
    family, options = OPTIONS[name]
    return write_sequence(family, **{**GEOMETRY, **COMMON, **options, **more})


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_the_files_without_new_options_keep_their_bytes(name):
    assert hashlib.md5(written(name).encode()).hexdigest() == BYTES[name]


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_the_reader_sees_the_stated_timing_and_a_non_cartesian_trajectory(name):
    code = encode(written(name))
    assert code.sequence.signature == "verified"
    assert code.tr_ms == pytest.approx(COMMON["tr_ms"], abs=1e-6)
    # A half spoke and a spiral are read from the centre: the first sample is half a dwell late.
    late = {"half": 0.01, "spiral": DWELL * 500}.get(name, 0.0)
    assert code.te_ms == pytest.approx(OPTIONS[name][1]["te_ms"] + late, abs=1e-3)
    assert not is_cartesian(code, (FOV, FOV))
    assert np.abs(code.k[:, 2]).max() < 1e-8


@pytest.mark.parametrize(
    ("name", "golden", "span"),
    [("full", False, math.pi), ("golden", True, math.pi), ("half", False, 2 * math.pi)],
)
def test_radial_samples_are_the_designed_spokes(name, golden, span):
    code = encode(written(name))
    spokes, per = code.readouts, len(code.k) // code.readouts
    assert spokes == math.ceil(N * span / 2)
    k = code.k[:, 0].reshape(spokes, per) + 1j * code.k[:, 1].reshape(spokes, per)
    step = span * (math.sqrt(5) - 1) / 2 if golden else span / spokes
    turn = np.exp(1j * step * np.arange(spokes))
    if name == "half":
        dwell, amp = 20e-6, 1.0 / (FOV * 1e-3 * 20e-6)
        rise = math.ceil(amp / (150.0 * GAMMA) / 1e-5) * 1e-5
        t = (np.arange(per) + 0.5) * dwell
        along = np.where(t < rise, amp * t**2 / (2 * rise), amp * (t - rise / 2))
        assert along[-1] == pytest.approx(N / (2 * FOV * 1e-3), rel=0.05)
    else:
        along = (np.arange(per) - N // 2) / (FOV * 1e-3)
    np.testing.assert_allclose(k, turn[:, None] * along[None], atol=1e-6)


def test_the_golden_step_is_the_librarys_radial_one():
    k, _ = nat.masks.nufft_trajectory(
        "golden_angle", N, N, {"num_spokes": 2, "samples_per_spoke": N}
    )
    k = np.asarray(k)
    theirs = math.atan2(k[1, 2 * N - 1], k[0, 2 * N - 1]) - math.atan2(k[1, N - 1], k[0, N - 1])
    second = encode(written("golden")).k[2 * N - 1]
    assert math.atan2(second[1], second[0]) == pytest.approx(theirs, abs=1e-5)


def test_spiral_samples_are_the_integral_of_the_design_on_an_archimedean_spiral():
    fov, raster = FOV * 1e-3, 1e-5
    grad = min(40e-3 * GAMMA, 1.0 / (fov * DWELL))
    g, steps = spiral_gradient(8, N / (2 * fov), fov, grad, 150.0 * GAMMA, raster)
    wave = g[:, 0] + 1j * g[:, 1]
    edges = np.concatenate([[0], np.cumsum((wave[1:] + wave[:-1]) * raster / 2)])
    per = int(steps * raster / DWELL + 1e-9)
    t = (np.arange(per) + 0.5) * DWELL
    i = (t / raster).astype(int)
    u = t - i * raster
    exact = edges[i] + wave[i] * u + (wave[i + 1] - wave[i]) * u**2 / (2 * raster)

    code = encode(written("spiral"))
    k = (code.k[:, 0] + 1j * code.k[:, 1]).reshape(8, per)
    turns = np.exp(2j * np.pi * np.arange(8) / 8)
    np.testing.assert_allclose(k, turns[:, None] * exact[None], atol=1e-6)
    # Against the curve itself, in grid steps of 1 / fov.
    lam = 8 / (2 * np.pi * fov)
    theta = np.linspace(0.0, N / (2 * fov) / lam * 1.02, 200_000)
    curve = lam * theta * np.exp(1j * theta)
    assert max(np.abs(curve - p).min() for p in k[0]) * fov < 0.05
    assert abs(k[0, -1]) * fov == pytest.approx(N / 2, abs=0.2)


@pytest.mark.parametrize(("grad_mt_m", "slew"), [(40.0, 150.0), (12.0, 60.0), (80.0, 200.0)])
def test_the_spiral_waveform_keeps_both_limits_on_the_raster_and_uses_them(grad_mt_m, slew):
    g, _ = spiral_gradient(4, 280.0, 0.224, grad_mt_m * 1e-3 * GAMMA, slew * GAMMA, 1e-5)
    size = np.hypot(g[:, 0], g[:, 1]) / (grad_mt_m * 1e-3 * GAMMA)
    rate = np.hypot(*np.diff(g, axis=0).T) / 1e-5 / (slew * GAMMA)
    assert size.max() <= 1.0 and rate.max() <= 1.0
    assert np.all(np.maximum(rate[5:-60], size[5:-61]) > 0.95)  # time-optimal: one limit is active
    assert not g[0].any() and not g[-1].any()


@pytest.mark.parametrize("dwell_us", [4.0, 20.0])
def test_the_spiral_file_holds_the_limits_and_nyquist(dwell_us):
    code = encode(written("spiral", dwell_us=dwell_us, tr_ms=100.0))
    k = code.k.reshape(8, -1, 3) * FOV * 1e-3  # grid steps
    dwell = dwell_us * 1e-6
    speed = np.linalg.norm(np.diff(k, axis=1), axis=2) / dwell / (FOV * 1e-3)
    rate = np.linalg.norm(np.diff(k, 2, axis=1), axis=2) / dwell**2 / (FOV * 1e-3)
    assert speed.max() <= 40e-3 * GAMMA and rate.max() <= 150.0 * GAMMA
    assert np.linalg.norm(np.diff(k, axis=1), axis=2).max() <= 1.0


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"matrix": (N, 2 * N)}, "square"),
        ({"interleaves": 0}, "interleaves"),
        ({"te_ms": 0.5}, "too short"),
    ],
)
def test_refusals(options, match):
    with pytest.raises(ValueError, match=match):
        written("spiral", **options)
    with pytest.raises(ValueError, match="half_spokes"):
        written("full", selective=False)


def phantom(cells):
    """Two Gaussians at the positions of ``scanner_fields.positions``, in pixels from the centre."""

    def pd(n, per):
        at = (torch.arange(n * per) + 0.5) / per - n // 2 - 0.5
        y, x = torch.meshgrid(at, at, indexing="ij")
        blob = lambda cy, cx, s: torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s**2))  # noqa: E731
        return blob(-3.0, -4.0, 2.0) + 0.6 * blob(5.0, 3.0, 1.7)

    full = lambda v: torch.full((cells * N, cells * N), v)  # noqa: E731
    maps = Maps(full(50.0), full(30.0), pd(N, cells), full(0.0), full(0.0))
    return maps, pd(N, 1).numpy()


def gridded(code, signal):
    k = code.k
    traj = np.ascontiguousarray(
        2 * np.pi * FOV * 1e-3 / N * k[:, [1, 0]].T, dtype=np.float32
    )  # rows, then columns, in radians per pixel
    dcf = np.empty(traj.shape[1], np.float32)
    nat.nufft2d_dcf_into(traj, N, N, 30, dcf)
    out = np.empty((signal.shape[0], N, N), np.complex64)
    nat.nufft2d_adjoint_into(traj, np.ascontiguousarray(signal.numpy()), out, weights=dcf)
    return out[0]


def error(got, truth):
    """NRMSE after the one complex scale that fits best."""
    scale = np.vdot(got, truth) / np.vdot(got, got)
    return np.linalg.norm(scale * got - truth) / np.linalg.norm(truth)


def played(text, maps):
    code = encode(text)
    scanner = ScannerCondition(3.0, 1, coil_seed=None)
    out = play(code.sequence, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-3)
    return code, out.signal


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_a_gridded_play_matches_the_object(name):
    maps, truth = phantom(2)
    code, signal = played(written(name), maps)
    got = gridded(code, signal)
    assert error(got, truth) < 0.08
    cart = write_sequence("gradient_echo", **GEOMETRY, **COMMON, te_ms=4.0)
    code, signal = played(cart, maps)
    reference = image(played_kspace(signal, code, (N, N), (FOV, FOV))[0][0].numpy())
    assert error(got, reference) < 0.08


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_pypulseq_reads_the_same_trajectory(name, tmp_path):
    pp = pytest.importorskip("pypulseq", reason="pypulseq (test tool only) is not installed")
    path = tmp_path / "x.seq"
    path.write_text(written(name))
    other = pp.Sequence()
    other.read(str(path))
    want = other.calculate_kspace()[0]
    np.testing.assert_allclose(encode(written(name)).k.T[:2], want[:2], atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_cuda_plays_them_as_the_cpu_does(name):
    maps, _ = phantom(1)
    _, want = played(written(name), maps)
    moved = {n: getattr(maps, n).cuda() for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    _, got = played(written(name), replace(maps, **moved))
    assert got.device.type == "cuda"
    torch.testing.assert_close(got.cpu(), want, atol=1e-4 * want.abs().max().item(), rtol=0.0)
