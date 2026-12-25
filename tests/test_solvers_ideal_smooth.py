"""``ideal_smooth`` of ``spectramr_io.solvers`` against SciPy's minimum of the same objective
written another way, on phantoms where ``dixon_two_point`` and ``ideal`` exchange water and fat over
whole regions, and on M4Raw images; CUDA against the host (``solver:ideal_smooth`` of
``precision_table.rs``)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import m4raw
from spectramr_io import gpu, solvers
from test_solvers_dixon import PEAKS_A, PEAKS_HZ, modulation, numpy_maps, phantom

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
THREE, SIX = (1.15, 2.3, 3.45), (1.2, 2.2, 3.2, 4.2, 5.2, 6.2)


def solve(name, s, te, device="cpu", peaks=PEAKS_HZ, **kw):
    f32 = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=device)  # noqa: E731
    arrays = {"te": f32(te), "fat_frequency": f32(peaks)}
    arrays["fat_amplitude"] = f32(PEAKS_A / PEAKS_A.sum())
    x = torch.from_numpy(np.ascontiguousarray(s, np.complex64)).to(device)
    return solvers.solve(name, x, arrays=arrays, **kw)


def smooth(s, te, **kw):
    return numpy_maps(solve("ideal_smooth", s, te, **{"noise_sigma": 1.0, **kw}))


def signal(size, ff, field, te, sigma=1.0, r2star=0.0):
    g, (fat, decay) = np.random.default_rng(0), modulation(te, r2star)
    t = np.asarray(te)[:, None, None] * 1e-3
    s = (1 - ff) * decay[:, None, None] + ff * fat[:, None, None]
    s = size * s * np.exp(1j * (2 * np.pi * field * t + 0.4))
    return s + sigma * (g.standard_normal(s.shape) + 1j * g.standard_normal(s.shape))


def cases(n=96, top=400.0):
    """The objects and fields (Hz) that a review of ``dixon_two_point`` used."""
    y, x = np.mgrid[:n, :n]
    r2 = ((x - n / 2) ** 2 + (y - n / 2) ** 2) / (n / 2) ** 2
    disc, blocks = 100.0 * (r2 < 0.81), (y // 8 + x // 8) % 5 == 0
    ff = np.where(blocks, 0.9, 0.1)
    yield "ramp", disc, ff, -top * x / n
    yield "bowl", disc, ff, top * (0.25 - 0.75 * r2 / 0.81)
    yield "saddle", disc, ff, top * 2.96 * ((x / n - 0.5) ** 2 - (y / n - 0.5) ** 2)
    gap = disc.copy()
    gap[:, n // 3 : n // 3 + n // 16] = gap[n // 2 : n // 2 + n // 16] = 0
    yield "parts", gap, ff, -top * x / n
    two = sum((x - c * n) ** 2 + (y - n / 2) ** 2 < (0.2 * n) ** 2 for c in (0.25, 0.75))
    yield "two", 100.0 * two, ff, np.where(x < n / 2, 0, 0.7 * top) + 0.05 * top * (y / n - 0.5)
    yield "fat", disc, np.where((y // 8 + x // 8) % 7 == 0, 0.1, 0.9), 50 * (x + y) / n + 120


CASES = {name: rest for name, *rest in cases()}


def swapped(out, ff, size):
    """The share of the object whose fat fraction is off by more than noise can explain."""
    return ((np.abs(out["fat_fraction"] - ff) > 0.3) & (out["valid"] > 0))[size > 0].mean()


@pytest.mark.parametrize("te", [THREE, SIX], ids=["three", "six"])
@pytest.mark.parametrize("case", CASES)
def test_no_region_is_swapped(case, te):
    size, ff, field = CASES[case]
    out = smooth(signal(size, ff, field, te), te)
    inside = size > 0
    assert swapped(out, ff, size) == 0
    assert (out["valid"][inside] == 1).all()
    assert np.sqrt(np.mean((out["b0"] - field)[inside] ** 2)) <= 1.5


def test_the_other_two_swap_whole_regions():
    """What the row is for: the cases above fail with two echoes, or with a choice per voxel."""
    for case, share in (("parts", 0.6), ("two", 0.4)):
        size, ff, field = CASES[case]
        s = signal(size, ff, field, THREE)[:2]
        out = numpy_maps(solve("dixon_two_point", s, THREE[:2], noise_sigma=1.0))
        assert swapped(out, ff, size) > share, case
    size, ff, field = CASES["fat"]
    out = numpy_maps(solve("ideal", signal(size, ff, field, THREE), THREE))
    assert swapped(out, ff, size) > 0.15


def residual(s, te, f, r2star):
    """What water and fat leave of the echoes at the field ``f``, and its slope in ``f``."""
    fat, decay = modulation(te, r2star)
    a = np.stack([decay, fat], 1)
    off = np.eye(len(te)) - a @ np.linalg.pinv(a)
    t = 2 * np.pi * np.asarray(te)[:, None] * 1e-3
    turned = s * np.exp(-1j * t * f)
    left = off @ turned
    return (abs(left) ** 2).sum(0), 2 * (left.conj() * (off @ (-1j * t * turned))).sum(0).real


def curvature(s, te, r2star):
    """The sum over the lags of the second derivative that the residual has at most."""
    fat, decay = modulation(te, r2star)
    a = np.stack([decay, fat], 1)
    p, t, lags = a @ np.linalg.pinv(a), 2 * np.pi * np.asarray(te) * 1e-3, {}
    for j, k in zip(*np.triu_indices(len(te), 1), strict=True):
        lag = round(t[k] - t[j], 9)
        lags[lag] = lags.get(lag, 0) + 2 * s[j].conj() * p[j, k] * s[k]
    return sum(lag**2 * abs(g) for lag, g in lags.items())


@pytest.mark.parametrize(("te", "r2star"), [(THREE, 0.0), (SIX, 0.03)], ids=["three", "six"])
def test_the_field_is_scipy_s_minimum(te, r2star):
    """From the planted field, on the residual itself instead of the sum of cosines."""
    optimize = pytest.importorskip("scipy.optimize")
    s, _, field, body = phantom(te, field=60.0, noise=2.0, n=40, m0=100.0, r2star=r2star)
    s = np.where(body, s, 0)
    lam, inside = 0.5, np.flatnonzero(body)
    y = s.reshape(len(te), -1)[:, inside] / abs(s).max()
    rank = np.full(body.size, -1)
    rank[inside] = np.arange(inside.size)
    rank = rank.reshape(body.shape)
    pairs = [(rank[:-1], rank[1:]), (rank[:, :-1], rank[:, 1:])]
    a, b = (np.concatenate([p[k].ravel() for p in pairs]) for k in (0, 1))
    a, b = a[(a >= 0) & (b >= 0)], b[(a >= 0) & (b >= 0)]
    weight = lam * curvature(y, te, r2star).mean()

    def objective(f):
        cost, slope = residual(y, te, f, r2star)
        jump = weight * (f[a] - f[b])
        np.add.at(slope, a, jump)
        np.subtract.at(slope, b, jump)
        return (cost.sum() + 0.5 * (jump * (f[a] - f[b])).sum()) * 1e3, slope * 1e3

    best = optimize.minimize(
        objective,
        field.ravel()[inside],
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 5000, "maxfun": 10000, "ftol": 1e-16, "gtol": 1e-9},
    )
    out = smooth(s, te, lam=lam, r2star=r2star, tol=1e-3, max_iter=200)
    got = out["b0"].ravel()[inside]
    print(f"off by {abs(got - best.x).max():.1e} Hz, field by {abs(got - field[body]).max():.1f}")
    assert np.abs(got - best.x).max() <= 0.05
    assert np.abs(got - field[body]).max() > 1  # The penalty and the noise did act.


@pytest.mark.parametrize("ff", [0.2, 0.9], ids=["water", "fat"])
@pytest.mark.parametrize("te", [THREE, SIX], ids=["three", "six"])
def test_a_row_of_voxels_reaches_the_global_minimum(te, ff):
    """Dynamic programming over every field of a grid finds the best of all local minima."""
    n, lam, step = 64, 0.1, 2.0
    x, share = np.linspace(-1, 1, n)[None], np.where(np.arange(n) // 7 % 3 == 0, 1 - ff, ff)[None]
    s = signal(np.full((1, n), 100.0), share, 100 * x - 20, te)
    grid = np.arange(-500, 500 + step, step)
    y = s.reshape(len(te), n)
    cost = np.stack([residual(y, te, f, 0.0)[0] for f in grid])
    weight = lam * curvature(y, te, 0.0).mean()
    pair = 0.5 * weight * (grid[:, None] - grid) ** 2
    best, came = cost[:, 0], []
    for v in range(1, n):
        came.append((best + pair).argmin(1))
        best = (best + pair).min(1) + cost[:, v]
    path = [int(best.argmin())]
    for back in came[::-1]:
        path.append(int(back[path[-1]]))
    got = smooth(s, te, lam=lam, tol=1e-3, max_iter=200)["b0"][0].astype(float)
    ours = residual(y, te, got, 0.0)[0].sum() + 0.5 * weight * (np.diff(got) ** 2).sum()
    assert ours <= best.min()  # The grid is coarser than the solver.
    assert np.abs(got - grid[path[::-1]]).max() <= 2 * step


def test_the_residual_is_that_of_the_maps_and_tells_a_field_in_the_wrong_place():
    size, ff, _ = CASES["bowl"]
    inside, x = size > 0, np.arange(96) / 96 / 0.9 - 0.5 / 0.9
    fat, _ = modulation(SIX)
    t = np.asarray(SIX)[:, None, None] * 1e-3
    left = []
    for share in (0.1, 0.8):
        s = signal(size, ff, share * x / 1e-3 + 0 * size, SIX, r2star=0.02)
        for newton in (0, 5):
            out = smooth(s, SIX, r2star=0.02, newton=newton)
            model = out["water"] + out["fat"] * fat[:, None, None]
            model = model * np.exp((2j * np.pi * out["b0"] - 1e3 * out["r2star"]) * t)
            want = np.sqrt((np.abs(s - model) ** 2).sum(0))
            good = out["valid"] > 0
            assert np.abs(out["residual"] - want)[inside & good].max() <= 1e-3
            assert np.array_equal(np.isnan(out["residual"]), ~good)
            assert good[inside].all() or (share, newton) == (0.8, 5)
            if not good[inside].all():  # Newton ran off.
                assert np.isnan(out["b0"][~good]).all()
            assert np.nanmax(np.abs(out["b0"])[inside]) < 2000
            assert np.nanmax(out["r2star"][inside]) < 14 / (SIX[-1] - SIX[0])
        left.append(smooth(s, SIX, r2star=0.02)["residual"][inside])
        wrong = swapped(smooth(s, SIX, r2star=0.02), ff, size)
        assert (wrong > 0.2) == (share == 0.8)
    level = np.sqrt(2 * len(SIX) - 5)
    assert np.quantile(left[0], 0.999) < 2 * level
    assert (left[1] > 2 * level).mean() >= wrong


def test_a_wrong_sign_or_unit_of_the_peaks_fails():
    size, ff, field = CASES["two"]
    s = signal(size, ff, field, SIX)
    for peaks in (-PEAKS_HZ, PEAKS_HZ / 127.7):  # Water below fat; ppm.
        assert swapped(smooth(s, SIX, peaks=peaks), ff, size) > 0.9
    turned = smooth(s.conj(), SIX, peaks=-PEAKS_HZ)
    assert swapped(turned, ff, size) == 0
    assert np.sqrt(np.mean((turned["b0"] + field)[size > 0] ** 2)) <= 1.5


def test_r2star_decides_noisy_echoes_far_apart():
    """1.5 T, 3 echoes, SNR 20: a decay of 50/s that is left out exchanges water and fat."""
    te, (size, ff, field) = (2.3, 4.6, 6.9), CASES["two"]
    g, half = np.random.default_rng(1), PEAKS_HZ / 2
    t = np.asarray(te)[:, None, None] * 1e-3
    fat = (PEAKS_A / PEAKS_A.sum() * np.exp(2j * np.pi * half * t)).sum(-1, keepdims=True)
    s = size * (1 - ff + ff * fat) * np.exp(2j * np.pi * field / 2 * t - 50 * t)
    s = s + 5 * (g.standard_normal(s.shape) + 1j * g.standard_normal(s.shape))
    shares = [
        swapped(smooth(s, te, peaks=half, noise_sigma=5.0, r2star=r), ff, size) for r in (0.05, 0.0)
    ]
    assert shares[0] <= 1e-3
    assert shares[1] >= 0.4


def test_the_field_of_one_object_may_span_a_third_of_the_period():
    """The documented limit: past it the start lies in another basin over part of the object."""
    size, ff, _ = CASES["bowl"]
    x = np.arange(96) / 96 / 0.9 - 0.5 / 0.9
    wrong = [
        swapped(smooth(signal(size, ff, share * x / 1.15e-3 + 0 * size, THREE), THREE), ff, size)
        for share in (0.35, 0.8)
    ]
    assert wrong[0] == 0
    assert wrong[1] > 0.1


def test_newton_refines_the_field_and_the_decay_of_each_voxel():
    size, ff, field = CASES["bowl"]
    s = signal(size, ff, field, SIX, sigma=0.05, r2star=0.04)
    out = smooth(s, SIX, noise_sigma=0.05, r2star=0.03, newton=5)
    inside = size > 0
    assert np.abs(out["b0"] - field)[inside].max() <= 0.2
    assert np.abs(out["r2star"] - 0.04)[inside].max() <= 1e-3
    assert np.abs(out["fat_fraction"] - ff)[inside].max() <= 0.01


def test_m4raw_images_with_planted_fat_and_field():
    """The coil-combined image is water or fat by squares; its own phase stays in both."""
    k, maps = m4raw((8,))
    x = np.fft.ifftshift(k[0].numpy().astype(complex), axes=(-2, -1))
    x = np.fft.fftshift(np.fft.ifft2(x, norm="ortho"), axes=(-2, -1))
    image = (maps[0].numpy().conj() * x).sum(0)
    image = 100 * image / np.quantile(abs(image), 0.99)
    y, x = np.mgrid[:256, :256]
    ff = np.where((x // 24 + y // 24) % 3 == 0, 0.9, 0.1)
    field = 130 * np.sin(x / 90) + 0.4 * (y - 128)
    s = signal(image, ff, field, THREE, sigma=1.0)
    out = smooth(s, THREE)
    head = abs(image) > 15
    assert (out["valid"][head] == 1).all()
    assert (np.abs(out["fat_fraction"] - ff) > 0.4)[head].mean() <= 1e-3
    assert np.median(np.abs(out["b0"] - field)[head]) <= 3
    assert swapped(numpy_maps(solve("ideal", s, THREE)), ff, head) > 0.01


def test_items_are_solved_alone_and_an_empty_one_is_reported():
    names = ("ramp", "two")
    s = np.stack([signal(*CASES[c], THREE) for c in names] + [np.zeros((3, 96, 96))])
    res = solve("ideal_smooth", s, THREE, noise_sigma=1.0)
    assert res.status()[2] == "no_signal"
    out = numpy_maps(res)
    for n in range(2):
        for name, x in smooth(s[n], THREE).items():
            assert np.array_equal(out[name][n], x, equal_nan=True), name
    assert all(not out[name][2].any() for name in ("water", "fat", "valid"))


def test_bad_input_is_refused_by_name():
    s = signal(*CASES["ramp"], SIX)
    with pytest.raises(ValueError, match="ideal_smooth: needs an image series.*dixon_two_point"):
        smooth(s[:2], SIX[:2])
    with pytest.raises(ValueError, match="ideal_smooth: needs an image series"):
        smooth(s, SIX[:5])
    with pytest.raises(ValueError, match="ideal_smooth: te must hold at least 3 distinct"):
        smooth(s[:3], (1.2, 1.2, 2.2))
    with pytest.raises(ValueError, match="ideal_smooth: echo times must differ"):
        smooth(s[:4], (1.2, 1.2001, 2.2, 3.2))
    with pytest.raises(ValueError, match="ideal_smooth: the fat modulation is the same"):
        smooth(s, SIX, peaks=0 * PEAKS_HZ)
    with pytest.raises(ValueError, match="ideal_smooth: the fat modulation is the same"):
        smooth(s, np.asarray(SIX) * 1e-3)  # Seconds.
    with pytest.raises(ValueError, match="ideal_smooth: with r2star 50 1/ms"):
        smooth(s, SIX, r2star=50.0)  # 1/s.
    with pytest.raises(ValueError, match="noise_sigma"):
        solve("ideal_smooth", s, SIX)
    with pytest.raises(ValueError, match="lam"):
        smooth(s, SIX, lam=0.0)


@CUDA
@pytest.mark.parametrize("te", [THREE, SIX], ids=["three", "six"])
@pytest.mark.parametrize("newton", [0, 5])
def test_cuda_agrees_with_the_host(te, newton):
    s = np.stack([signal(*CASES[c], te) for c in CASES])
    host, device = (
        numpy_maps(solve("ideal_smooth", s, te, d, noise_sigma=1.0, newton=newton))
        for d in ("cpu", "cuda")
    )
    assert np.array_equal(host["valid"], device["valid"])
    for name, x in host.items():
        off = np.nanmax(np.abs(device[name] - x)) / max(np.nanmax(np.abs(x)), 1e-9)
        print(f"{name}: {off:.1e}")
        assert off <= 1e-5, name
        assert np.array_equal(np.isnan(x), np.isnan(device[name]))
