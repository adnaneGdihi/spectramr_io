"""``bssfp_planet`` and ``bssfp_oracle`` of ``spectramr_io.solvers`` on phase-cycled series whose
steady state comes from a Bloch matrix equation, with noise, and against float64 NumPy references;
CUDA against the host (``solver:bssfp_planet``, ``solver:bssfp_oracle`` of ``precision_table.rs``).
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
METHODS = ["bssfp_planet", "bssfp_oracle"]
STACK = Path(DB) / "external/oracle_bssfp/extracted/bssfp_phasecycled_stack.nii"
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


def solve(method, s, degrees, sigma, device="cpu", b1=None, **kw):
    x, kw = solve_arguments(s, degrees, device, b1, noise_sigma=float(sigma), **kw)
    return solvers.solve(method, x, **kw)


def numpy_maps(res):
    return {k: v.cpu().numpy() for k, v in res.outputs.items()}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [6, 12])
@pytest.mark.parametrize("tissue", TISSUES)
def test_the_steady_state_gives_its_tissue_back(method, n, tissue):
    f, degrees = fields(limit=62.0, n=200, h=10), even(n, 10.0)
    s, sigma = series(tissue, f, degrees)
    got = numpy_maps(solve(method, s, degrees, sigma))
    assert (got["valid"] == 1).all()
    for key, want, tol in (
        ("t1", tissue[0], 2e-3),
        ("t2", tissue[1], 2e-3),
        ("m0", 1000, 2e-3),
    ):
        np.testing.assert_allclose(got[key], want, rtol=tol, err_msg=key)
    np.testing.assert_allclose(got["b0"], f, atol=0.02)
    assert got["residual"].max() < 1e-2


def test_oracle_takes_four_cycles_and_any_echo_and_angle():
    f, degrees = fields(limit=40.0, n=200, h=10), even(4)
    for angle, te in ((10.0, 2.0), (30.0, 7.0), (60.0, 4.0)):
        s, sigma = series((830, 80), f, degrees, angle=angle, te=te)
        got = numpy_maps(solve("bssfp_oracle", s, degrees, sigma, flip_angle=angle, te=te))
        assert (got["valid"] == 1).all()
        np.testing.assert_allclose(got["t1"], 830, rtol=5e-3)
        np.testing.assert_allclose(got["t2"], 80, rtol=5e-3)
        np.testing.assert_allclose(got["b0"], f, atol=0.05)


@pytest.mark.parametrize("method", METHODS)
def test_the_b1_map_scales_the_angle_and_te_the_decay(method):
    f, degrees, b1 = (
        fields(limit=40.0, n=200, h=10),
        even(8),
        np.linspace(0.8, 1.2, 200).reshape(10, 20),
    )
    s, sigma = series((830, 80), f, degrees, angle=ANGLE * b1)
    got = numpy_maps(solve(method, s, degrees, sigma, b1=b1))
    np.testing.assert_allclose(got["t1"], 830, rtol=3e-3)
    np.testing.assert_allclose(got["t2"], 80, rtol=3e-3)
    without = numpy_maps(solve(method, s, degrees, sigma))
    assert np.abs(without["t1"] / 830 - 1).max() > 0.2
    decayed = numpy_maps(solve(method, s, degrees, sigma, b1=b1, te=None))
    np.testing.assert_allclose(decayed["m0"], 1000 * np.exp(-TE / 80), rtol=3e-3)


def test_below_the_ernst_angle_planet_is_not_valid_and_oracle_is_right():
    tissue, degrees, f = (100, 60), even(12), fields(n=200, h=10)
    kw = {"angle": 15.0, "tr": 5.0, "te": 2.5}  # the Ernst angle is 18 degrees
    s, sigma = series(tissue, f, degrees, **kw)

    def of(method):
        kw = {"flip_angle": 15.0, "tr": 5.0, "te": 2.5}
        return numpy_maps(solve(method, s, degrees, sigma, **kw))

    assert not of("bssfp_planet")["valid"].any()
    oracle = of("bssfp_oracle")
    assert (oracle["valid"] == 1).all()
    np.testing.assert_allclose(oracle["t1"], 100, rtol=3e-3)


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


def oracle(y, phi, c):
    """The three modes as sums of the two aliased geometric series, by a root finder."""
    from scipy.optimize import root

    n = len(y)
    modes = [(y * np.exp(1j * k * (phi - phi[0]))).mean() for k in (-1, 0, 1)]
    scale = abs(modes[1])

    def off(v):
        up, down, z = v[0] + 1j * v[1], v[2] + 1j * v[3], v[4] + 1j * v[5]
        up, down, w = up / (1 - z**n), down / (1 - np.conj(z) ** n), np.conj(z)
        e = [
            down + up * z ** (n - 1) - modes[0] / scale,
            up + down * w ** (n - 1) - modes[1] / scale,
            up * z + down * w ** (n - 2) - modes[2] / scale,
        ]
        return [part for v in e for part in (v.real, v.imag)]

    z = modes[2] / modes[1]
    start = np.array([modes[1], modes[0], scale * z]) / scale
    v = root(off, [part for v in start for part in (v.real, v.imag)], tol=1e-14).x
    z, x = v[4] + 1j * v[5], np.hypot(v[2], v[3]) / np.hypot(v[0], v[1])
    return (
        (abs(z) + x) / (1 + x * abs(z)),
        2 * abs(z) / (1 + abs(z) ** 2),
        np.angle(z) + phi[0],
    )


@pytest.mark.parametrize(("method", "find"), [("bssfp_planet", planet), ("bssfp_oracle", oracle)])
def test_it_is_the_numpy_reference(method, find):
    degrees, c = even(8, 20.0), np.cos(np.radians(ANGLE))
    s, sigma = series((830, 80), fields(120, h=10), degrees, snr=80, seed=4)
    s = s.astype(np.complex64)
    got, phi = numpy_maps(solve(method, s, degrees, sigma)), np.radians(degrees)
    assert got["valid"].mean() > 0.95
    for v in zip(*np.nonzero(got["valid"]), strict=True):
        y = s[(slice(None), *v)].astype(complex)
        a, b, turn = find(y, phi, c)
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


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("tissue", TISSUES)
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_tissue_is_valid_and_unbiased_with_noise(method, tissue, scale):
    degrees, f = even(12), fields()
    s, sigma = series(tissue, f, degrees, snr=100, seed=1)
    got = numpy_maps(solve(method, scale * s, degrees, scale * sigma))
    ok = got["valid"] > 0
    assert ok.mean() > 0.98
    t1, t2 = got["t1"][ok] / tissue[0], got["t2"][ok] / tissue[1]
    print(f"{method} {tissue}: {ok.mean():.3f} valid, T1 {np.median(t1):.3f} +- {t1.std():.3f}")
    assert abs(np.median(t1) - 1) < 0.03 and abs(np.median(t2) - 1) < 0.03
    assert (np.abs(t1 - 1) > 0.5).mean() < 0.01
    assert abs(np.median(got["b0"][ok] - f[ok])) < 0.5
    # T1's reported deviation is the scatter of the estimate, which the ellipse fit exceeds.
    ratio = t1.std() / np.median(got["t1_sd"][ok] / tissue[0])
    assert 0.8 < ratio < (1.25 if method == "bssfp_oracle" else 2.5), ratio


@pytest.mark.parametrize("method", METHODS)
def test_a_fluid_the_noise_blurs_is_not_reported_wrong(method):
    """T1 and T2 of 4000 and 1800 ms at a TR of 8 ms: about 15 % at an SNR of 300, and lost at 50."""
    degrees = even(12)
    s, sigma = series((4000, 1800), fields(), degrees, snr=500, seed=1)
    got = numpy_maps(solve(method, s, degrees, sigma))
    ok = got["valid"] > 0
    assert ok.mean() > 0.95 and abs(np.median(got["t1"][ok]) / 4000 - 1) < 0.05
    s, sigma = series((4000, 1800), fields(), degrees, snr=50, seed=1)
    assert numpy_maps(solve(method, s, degrees, sigma))["valid"].mean() < 0.05


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
def test_noise_a_constant_and_silence_are_not_valid(method, sigma):
    g, degrees = np.random.default_rng(1), even(8)
    z = g.standard_normal((8, 100, 100)) + 1j * g.standard_normal((8, 100, 100))
    assert numpy_maps(solve(method, sigma * z, degrees, sigma))["valid"].mean() <= 0.005
    flat = numpy_maps(solve(method, sigma * (z + 50), degrees, sigma))
    assert flat["valid"].mean() <= 0.005
    for still in (np.zeros((8, 2, 3)), np.full((8, 2, 3), 7 + 3j) * sigma):
        got = numpy_maps(solve(method, still, degrees, 1e-3 * sigma))
        assert not got["valid"].any() and all(np.isnan(got[k]).all() for k in MAPS)


@pytest.mark.parametrize("share", [0.1, 0.2, 0.5])
@pytest.mark.parametrize("method", METHODS)
def test_a_voxel_with_a_fifth_of_fat_is_not_valid(method, share):
    """Fat and water 220 Hz apart are not one ellipse; a tenth of fat only shows in the residual."""
    degrees, f = even(12), fields(400, h=10)
    water, _ = series((830, 80), f, degrees)
    fat, _ = series((370, 130), f - 220, degrees)
    mix = (1 - share) * water + share * fat
    got = numpy_maps(solve(method, mix, degrees, 1e-3))
    if share < 0.2:
        size = np.sqrt((np.abs(mix) ** 2).sum(0))
        assert (got["residual"] > 0.03 * size).all()
    else:
        assert not got["valid"].any()


@pytest.mark.parametrize("method", METHODS)
def test_an_item_is_solved_alone_or_in_a_batch_alike(method):
    degrees, f = even(6), fields(400, h=20)
    a, sigma = series((830, 80), f, degrees, snr=100)
    b, _ = series((300, 60), f, degrees, snr=30, seed=2)
    b[:, 0] = 0
    b1 = np.linspace(0.8, 1.1, 400).reshape(20, 20)
    both = solve(
        method,
        np.stack([a, b, 0 * a]),
        degrees,
        sigma,
        b1=np.stack([0 * b1 + 1, b1, b1]),
    )
    one = solve(method, b, degrees, sigma, b1=b1)
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key
    assert both.status() == ["converged", "converged", "no_signal"]
    want = one.outputs["valid"].double().mean()
    assert 0 < want < 1 and one.info["valid_share"].item() == pytest.approx(want.item())


@pytest.mark.parametrize("method", METHODS)
def test_refusals(method):
    s, sigma = series((830, 80), fields(20, h=4), even(6))

    def call(n=6, degrees=None, **kw):
        degrees = even(6)[:n] if degrees is None else degrees
        return solve(method, s[:n], degrees, sigma, **kw)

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
            solvers.solve(method, x, arrays=arrays, **kw)
    with pytest.raises(ValueError, match="phase_cycle"):
        solvers.solve(method, x, **given)


@CUDA
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [6, 13])
def test_on_cuda_is_the_host(method, n):
    degrees, f = even(n, 5.0), fields(1200, h=30)
    a, sigma = series((830, 80), f, degrees, snr=60)
    b, _ = series((300, 60), f[::-1], degrees, snr=12, seed=2)
    b1 = np.stack([np.linspace(0.8, 1.1, 1200).reshape(f.shape), 0 * f + 1])
    x = np.stack([a, b])
    host = solve(method, x, degrees, sigma, b1=b1).outputs
    dev = solve(method, x, degrees, sigma, "cuda", b1=b1).outputs
    assert 0.1 < host["valid"].mean() < 1
    for key, want in host.items():
        got = dev[key].cpu()
        assert torch.equal(got.isnan(), want.isnan()), key
        want, got = want.nan_to_num(), got.nan_to_num()
        assert (got - want).abs().max() <= 1e-6 * want.abs().max(), key


@pytest.mark.skipif(not STACK.exists(), reason="needs external/oracle_bssfp")
@pytest.mark.parametrize("method", METHODS)
def test_the_published_series_is_an_ellipse_in_one_sense_of_the_cycle(method):
    """In vivo, 20 increments of 18 degrees. Only which voxels fit is looked at: the header leaves
    the TR of a shot open, so the values are not those of the tissue."""
    nib = pytest.importorskip("nibabel")
    v = np.asarray(nib.load(STACK).dataobj, np.float32)
    s = np.moveaxis(v[..., :40:2] + 1j * v[..., 1:40:2], -1, 0)
    size = np.sqrt((np.abs(s) ** 2).sum(0))
    bright = size > np.percentile(size, 70)
    share = []
    for sense in (1, -1):
        degrees = sense * 18.0 * np.arange(20) % 360
        got = numpy_maps(solve(method, s, degrees, 1e-3 * size[bright].mean()))
        share.append(got["valid"][bright].mean())
    print(f"{method}: {share[0]:.3f} valid, in the other sense {share[1]:.3f}")
    assert share[0] > 0.3 and share[1] < 0.01
