"""``bssfp_planet`` of ``spectramr_io.solvers`` on phase-cycled series whose steady state comes from a
Bloch matrix equation, with noise, and against a float64 NumPy reference; CUDA against the host (``solver:bssfp_planet`` of ``precision_table.rs``).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
TR, TE, ANGLE = 8.0, 4.0, 30.0
TISSUES = [(830, 80), (1400, 100), (300, 60), (500, 30), (1900, 150)]
MAPS = ("t1", "t2", "m0", "b0", "t1_sd", "t2_sd", "residual")


def even(n, start=0.0):
    return start + 360.0 * np.arange(n) / n


def steady_state(t1, t2, f, degrees, angle=ANGLE, tr=TR, te=TE):
    """``(N, *shape)`` transverse magnetisation at the echo: the fixed point of one TR, by a linear
    solve, in the frame that follows the RF phase."""
    t1, t2, f, angle = np.broadcast_arrays(*(np.asarray(v, float) for v in (t1, t2, f, angle)))
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    e1, e2, o = np.exp(-tr / t1), np.exp(-tr / t2), np.zeros_like(c)
    pulse = np.stack([o + 1, o, o, o, c, s, o, -s, c], -1).reshape(*c.shape, 3, 3)
    out = []
    for p in np.radians(degrees):
        y = 2 * np.pi * f * tr * 1e-3 - p
        turn = np.stack(
            [
                e2 * np.cos(y),
                -e2 * np.sin(y),
                o,
                e2 * np.sin(y),
                e2 * np.cos(y),
                o,
                o,
                o,
                e1,
            ],
            -1,
        )
        rest = np.stack([o, o, 1 - e1], -1)[..., None]
        m = np.linalg.solve(np.eye(3) - pulse @ turn.reshape(*c.shape, 3, 3), pulse @ rest)[..., 0]
        out.append(m[..., 0] + 1j * m[..., 1])
    return np.stack(out) * np.exp(-te / t2 + 2j * np.pi * f * te * 1e-3)


def series(tissue, f, degrees, snr=None, m0=1000.0, seed=0, **kw):
    """``(N, *f.shape)`` and the noise per channel, the mean signal over ``snr``."""
    s = m0 * np.exp(0.7j) * steady_state(*tissue, f, degrees, **kw)
    if snr is None:
        return s, 1e-6 * m0
    g = np.random.default_rng(seed)
    sigma = np.abs(s).mean() / snr
    return s + sigma * (g.standard_normal(s.shape) + 1j * g.standard_normal(s.shape)), sigma


def fields(n=2000, limit=60.0, h=40):
    return np.linspace(-limit, limit, n).reshape(h, -1)


def solve_arguments(s, degrees, device="cpu", b1=None, **kw):
    def f32(v):
        return torch.tensor(np.asarray(v), dtype=torch.float32, device=device)

    arrays = {"phase_cycle": f32(degrees)} | ({} if b1 is None else {"b1": f32(b1)})
    x = torch.from_numpy(np.ascontiguousarray(s, np.complex64)).to(device)
    return x, {"arrays": arrays, "tr": TR, "flip_angle": ANGLE, "te": TE, **kw}


def solve(s, degrees, sigma, device="cpu", b1=None, **kw):
    x, kw = solve_arguments(s, degrees, device, b1, noise_sigma=float(sigma), **kw)
    return solvers.solve("bssfp_planet", x, **kw)


def numpy_maps(res):
    return {k: v.cpu().numpy() for k, v in res.outputs.items()}


@pytest.mark.parametrize("n", [6, 12])
@pytest.mark.parametrize("tissue", TISSUES)
def test_the_steady_state_gives_its_tissue_back(n, tissue):
    f, degrees = fields(limit=62.0, n=200, h=10), even(n, 10.0)
    s, sigma = series(tissue, f, degrees)
    got = numpy_maps(solve(s, degrees, sigma))
    assert (got["valid"] == 1).all()
    for key, want, tol in (
        ("t1", tissue[0], 2e-3),
        ("t2", tissue[1], 2e-3),
        ("m0", 1000, 2e-3),
    ):
        np.testing.assert_allclose(got[key], want, rtol=tol, err_msg=key)
    np.testing.assert_allclose(got["b0"], f, atol=0.02)
    assert got["residual"].max() < 1e-2


def test_the_b1_map_scales_the_angle_and_te_the_decay():
    f, degrees, b1 = (
        fields(limit=40.0, n=200, h=10),
        even(8),
        np.linspace(0.8, 1.2, 200).reshape(10, 20),
    )
    s, sigma = series((830, 80), f, degrees, angle=ANGLE * b1)
    got = numpy_maps(solve(s, degrees, sigma, b1=b1))
    np.testing.assert_allclose(got["t1"], 830, rtol=3e-3)
    np.testing.assert_allclose(got["t2"], 80, rtol=3e-3)
    without = numpy_maps(solve(s, degrees, sigma))
    assert np.abs(without["t1"] / 830 - 1).max() > 0.2
    decayed = numpy_maps(solve(s, degrees, sigma, b1=b1, te=None))
    np.testing.assert_allclose(decayed["m0"], 1000 * np.exp(-TE / 80), rtol=3e-3)


def test_below_the_ernst_angle_planet_is_not_valid():
    tissue, degrees, f = (100, 60), even(12), fields(n=200, h=10)
    kw = {"angle": 15.0, "tr": 5.0, "te": 2.5}  # the Ernst angle is 18 degrees
    s, sigma = series(tissue, f, degrees, **kw)

    def of():
        kw = {"flip_angle": 15.0, "tr": 5.0, "te": 2.5}
        return numpy_maps(solve(s, degrees, sigma, **kw))

    assert not of("bssfp_planet")["valid"].any()


def planet(y, phi, c):
    """T1, T2 over TR of one voxel: Fitzgibbon's pencil on the raw conic, its axes by ``eigh`` and
    the phases by ``lstsq``."""
    size = np.abs(y).max()
    x, u = y.real / size, y.imag / size
    design = np.stack([x * x, x * u, u * u, x, u, np.ones_like(x)], 1)
    scatter, hold = design.T @ design, np.zeros((6, 6))
    hold[0, 2] = hold[2, 0] = 2
    hold[1, 1] = -1
    values, vectors = np.linalg.eig(np.linalg.solve(scatter, hold))
    q = vectors[:, np.argmax(values.real)].real
    shape = np.array([[q[0], q[1] / 2], [q[1] / 2, q[2]]])
    centre = np.linalg.solve(shape, -q[3:5] / 2)
    level = centre @ shape @ centre - q[5]
    across, axes = np.linalg.eigh(np.linalg.inv(shape / level))
    near, far = np.sqrt(across)
    axis = axes[:, 0] * np.sign(axes[:, 0] @ centre)
    mid = axis @ centre
    b = (np.sqrt((mid * near) ** 2 - (mid**2 + far**2) * (near**2 - far**2)) - mid * near) / (
        mid**2 + far**2
    )
    a = far / (mid * np.sqrt(1 - b * b) + b * far)
    m = mid * (1 - b * b) / (1 - a * b)
    along = axis @ np.stack([x, u])
    cosine = (m - along) / (a * m - b * along)
    k = np.linalg.lstsq(np.stack([np.cos(phi), np.sin(phi)], 1), cosine, rcond=None)[0]
    return a, b, np.arctan2(k[1], k[0])


def test_it_is_the_numpy_reference():
    degrees, c = even(8, 20.0), np.cos(np.radians(ANGLE))
    s, sigma = series((830, 80), fields(120, h=10), degrees, snr=80, seed=4)
    s = s.astype(np.complex64)
    got, phi = numpy_maps(solve(s, degrees, sigma)), np.radians(degrees)
    assert got["valid"].mean() > 0.95
    for v in zip(*np.nonzero(got["valid"]), strict=True):
        y = s[(slice(None), *v)].astype(complex)
        a, b, turn = planet(y, phi, c)
        e1 = (a * (1 + c) - b * (1 + a * a * c)) / (a * (1 + c) - b * (c + a * a))
        shape = (1 - a * np.exp(-1j * (turn - phi))) / (1 - b * np.cos(turn - phi))
        gain, left = np.linalg.lstsq(shape[:, None], y, rcond=None)[:2]
        d = 1 - e1 * c - a * a * (e1 - c)
        want = {
            "t1": -TR / np.log(e1),
            "t2": -TR / np.log(a),
            "m0": abs(gain[0]) * d / ((1 - e1) * np.sin(np.radians(ANGLE))) * a ** (-TE / TR),
            "b0": np.angle(np.exp(1j * turn)) * 1e3 / (2 * np.pi * TR),
            "residual": np.sqrt(left[0]),
        }
        for key, value in want.items():
            assert got[key][v] == pytest.approx(value, rel=2e-6, abs=2e-5), (key, v)


@pytest.mark.parametrize("tissue", TISSUES)
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_tissue_is_valid_and_unbiased_with_noise(tissue, scale):
    degrees, f = even(12), fields()
    s, sigma = series(tissue, f, degrees, snr=100, seed=1)
    got = numpy_maps(solve(scale * s, degrees, scale * sigma))
    ok = got["valid"] > 0
    assert ok.mean() > 0.98
    t1, t2 = got["t1"][ok] / tissue[0], got["t2"][ok] / tissue[1]
    print(f"{tissue}: {ok.mean():.3f} valid, T1 {np.median(t1):.3f} +- {t1.std():.3f}")
    assert abs(np.median(t1) - 1) < 0.03 and abs(np.median(t2) - 1) < 0.03
    assert (np.abs(t1 - 1) > 0.5).mean() < 0.01
    assert abs(np.median(got["b0"][ok] - f[ok])) < 0.5
    # T1's reported deviation is the scatter of the estimate, which the ellipse fit exceeds.
    ratio = t1.std() / np.median(got["t1_sd"][ok] / tissue[0])
    assert 0.8 < ratio < 2.5, ratio


def selected(n, snr, tissue, **kw):
    """The share of valid voxels, their median T1 over the truth, and the share of all voxels that
    are valid with T1 more than 30 % off."""
    s, sigma = series(tissue, fields(), even(n), snr=snr, seed=1)
    got = numpy_maps(solve(s, even(n), sigma, **kw))
    ok, t1 = got["valid"] > 0, got["t1"] / tissue[0]
    return ok.mean(), np.median(t1[ok]) if ok.any() else 1.0, (ok & (np.abs(t1 - 1) > 0.3)).mean()


@pytest.mark.parametrize("n", [6, 12])
@pytest.mark.parametrize("snr", [20, 50, 100])
def test_the_voxels_that_are_kept_are_not_the_ones_that_read_short(n, snr):
    for tissue in ((830, 80), (1400, 100), (1900, 250), (4000, 1800)):
        share, median, wrong = selected(n, snr, tissue)
        print(f"{tissue}: {share:.3f} valid, median {median:.2f}, {wrong:.4f} valid and wrong")
        assert share < 0.1 or abs(median - 1) < 0.15
        assert wrong < 0.1
    share, median, _ = selected(6, 20, (1400, 100), max_sd=0.3)
    assert share > 0.1 and median < 0.7  # what the default leaves out


def test_a_fluid_the_noise_blurs_is_not_reported_wrong():
    """T1 and T2 of 4000 and 1800 ms at a TR of 8 ms: lost at an SNR of 50."""
    degrees = even(12)
    s, sigma = series((4000, 1800), fields(), degrees, snr=800, seed=1)
    got = numpy_maps(solve(s, degrees, sigma))
    ok = got["valid"] > 0
    assert ok.mean() > 0.95 and abs(np.median(got["t1"][ok]) / 4000 - 1) < 0.05
    s, sigma = series((4000, 1800), fields(), degrees, snr=50, seed=1)
    assert numpy_maps(solve(s, degrees, sigma))["valid"].mean() < 0.05


@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
def test_noise_a_constant_and_silence_are_not_valid(sigma):
    g, degrees = np.random.default_rng(1), even(8)
    z = g.standard_normal((8, 100, 100)) + 1j * g.standard_normal((8, 100, 100))
    assert numpy_maps(solve(sigma * z, degrees, sigma))["valid"].mean() <= 0.005
    flat = numpy_maps(solve(sigma * (z + 50), degrees, sigma))
    assert flat["valid"].mean() <= 0.005
    for still in (np.zeros((8, 2, 3)), np.full((8, 2, 3), 7 + 3j) * sigma):
        got = numpy_maps(solve(still, degrees, 1e-3 * sigma))
        assert not got["valid"].any() and all(np.isnan(got[k]).all() for k in MAPS)


@pytest.mark.parametrize("share", [0.1, 0.2, 0.5])
def test_fat_in_the_voxel_is_only_partly_rejected(share):
    """Fat and water 220 Hz apart are not one ellipse. Without noise a fifth of fat is rejected; with
    noise a part of it is valid, and a tenth is valid with a wrong T1."""
    degrees, f = even(12), fields(400, h=10)
    water, _ = series((830, 80), f, degrees)
    fat, _ = series((370, 130), f - 220, degrees)
    mix = (1 - share) * water + share * fat
    got = numpy_maps(solve(mix, degrees, 1e-3))
    if share < 0.2:
        size = np.sqrt((np.abs(mix) ** 2).sum(0))
        assert (got["residual"] > 0.03 * size).all()
    else:
        assert not got["valid"].any()
    sigma = np.abs(mix).mean() / 100
    g = np.random.default_rng(1)
    noise = sigma * (g.standard_normal(mix.shape) + 1j * g.standard_normal(mix.shape))
    got = numpy_maps(solve(mix + noise, degrees, sigma))
    ok = got["valid"] > 0
    low, high = {0.1: (0.95, 1.0), 0.2: (0.1, 0.4), 0.5: (0.0, 0.01)}[share]
    print(
        f"{share}: {ok.mean():.3f} valid, median T1 {np.median(got['t1'][ok]) if ok.any() else 0}"
    )
    assert low <= ok.mean() <= high
    if share < 0.5:
        assert 1.15 < np.median(got["t1"][ok]) / 830 < 1.35


def test_an_item_is_solved_alone_or_in_a_batch_alike():
    degrees, f = even(6), fields(400, h=20)
    a, sigma = series((830, 80), f, degrees, snr=100)
    b, _ = series((300, 60), f, degrees, snr=30, seed=2)
    b[:, 0] = 0
    b1 = np.linspace(0.8, 1.1, 400).reshape(20, 20)
    both = solve(
        np.stack([a, b, 0 * a]),
        degrees,
        sigma,
        b1=np.stack([0 * b1 + 1, b1, b1]),
    )
    one = solve(b, degrees, sigma, b1=b1)
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key
    assert both.status() == ["converged", "converged", "no_signal"]
    want = one.outputs["valid"].double().mean()
    assert 0 < want < 1 and one.info["valid_share"].item() == pytest.approx(want.item())


def test_refusals():
    s, sigma = series((830, 80), fields(20, h=4), even(6))

    def call(n=6, degrees=None, **kw):
        degrees = even(6)[:n] if degrees is None else degrees
        return solve(s[:n], degrees, sigma, **kw)

    call()
    with pytest.raises(ValueError, match="phase"):
        call(3)
    with pytest.raises(ValueError, match="phase increments"):
        call(degrees=[0, 60, 120, 180, 240, 360])
    for bad in ({"flip_angle": 180.0}, {"t1_min": 5e4}, {"significance": 1.0}):
        with pytest.raises(ValueError, match="flip_angle < 180"):
            call(**bad)
    with pytest.raises(ValueError, match="b1"):
        call(b1=np.ones((3, 3)))
    x = torch.from_numpy(s.astype(np.complex64))
    given = {"tr": TR, "flip_angle": ANGLE, "noise_sigma": 1.0}
    arrays = {"phase_cycle": torch.tensor(even(6), dtype=torch.float32)}
    for key in given:
        kw = {k: v for k, v in given.items() if k != key}
        with pytest.raises(ValueError, match=key):
            solvers.solve("bssfp_planet", x, arrays=arrays, **kw)
    with pytest.raises(ValueError, match="phase_cycle"):
        solvers.solve("bssfp_planet", x, **given)


@CUDA
@pytest.mark.parametrize("n", [6, 13])
def test_on_cuda_is_the_host(n):
    degrees, f = even(n, 5.0), fields(1200, h=30)
    a, sigma = series((830, 80), f, degrees, snr=60)
    b, _ = series((300, 60), f[::-1], degrees, snr=12, seed=2)
    b1 = np.stack([np.linspace(0.8, 1.1, 1200).reshape(f.shape), 0 * f + 1])
    x = np.stack([a, b])
    host = solve(x, degrees, sigma, b1=b1).outputs
    dev = solve(x, degrees, sigma, "cuda", b1=b1).outputs
    assert 0.1 < host["valid"].mean() < 1
    for key, want in host.items():
        got = dev[key].cpu()
        assert torch.equal(got.isnan(), want.isnan()), key
        want, got = want.nan_to_num(), got.nan_to_num()
        assert (got - want).abs().max() <= 1e-6 * want.abs().max(), key
