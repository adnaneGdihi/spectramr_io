"""``dixon_two_point`` of ``spectramr_io.solvers`` against a float64 NumPy reference that solves for
the same two candidates another way, and on six-peak fat phantoms with noise; CUDA against the
host (``solver:dixon_two_point`` of ``precision_table.rs``)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
PEAKS_HZ = np.array([-3.80, -3.40, -2.60, -1.94, -0.39, 0.60]) * 42.577 * 3.0
PEAKS_A = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048])
TES = [(1.15, 2.3), (1.3, 2.3), (2.4, 3.6)]
MAPS = ("water", "fat", "fat_fraction", "b0")


def modulation(te, r2star=0.0):
    t = np.asarray(te) * 1e-3
    c = (PEAKS_A / PEAKS_A.sum() * np.exp(2j * np.pi * PEAKS_HZ * t[:, None])).sum(1)
    return c * np.exp(-r2star * 1e3 * t), np.exp(-r2star * 1e3 * t)


def blur(x, n):
    for _ in range(n):
        for axis in (0, 1):
            x = (np.roll(x, 1, axis) + 2 * x + np.roll(x, -1, axis)) / 4
    return x


def phantom(te, field=100.0, noise=0.0, seed=0, n=96, m0=1000.0, r2star=0.0):
    """Echoes ``(2, n, n)``, the fat fraction, the field and the body: an oval of water with a rim
    of fat and discs in between, in a field of up to about ``field`` Hz."""
    g = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n] / n - 0.5
    body = (x / 0.42) ** 2 + (y / 0.36) ** 2 < 1
    ff = np.where((x / 0.34) ** 2 + (y / 0.28) ** 2 < 1, 0.05, 0.95)
    for part in (0.2, 0.5, 0.9, 0.0, 1.0):
        cx, cy, r = *g.uniform(-0.2, 0.2, 2), g.uniform(0.04, 0.08)
        ff = np.where((x - cx) ** 2 + (y - cy) ** 2 < r * r, part, ff)
    ff = blur(ff, 1)
    f = 1.5 * field * (x + 0.8 * y + 1.3 * x * y)
    water, fat = modulation(te, r2star)[1], modulation(te, r2star)[0]
    t = np.asarray(te)[:, None, None] * 1e-3
    s = m0 * body * ((1 - ff) * water[:, None, None] + ff * fat[:, None, None])
    s = s * np.exp(1j * (2 * np.pi * f * t + 1 + 2 * x))
    s = s + noise * (g.standard_normal(s.shape) + 1j * g.standard_normal(s.shape))
    return s, ff, f, body


def solve(s, te, device="cpu", sigma=1.0, **kw):
    f32 = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=device)  # noqa: E731
    arrays = {"te": f32(te), "fat_frequency": f32(PEAKS_HZ), "fat_amplitude": f32(PEAKS_A)}
    x = torch.from_numpy(np.ascontiguousarray(s, np.complex64)).to(device)
    return solvers.solve(
        "dixon_two_point", x, arrays=kw.pop("arrays", arrays), noise_sigma=sigma, **kw
    )


def numpy_maps(res):
    return {k: v.cpu().numpy() for k, v in res.outputs.items()}


def reference(s, te, window=32, smooth=2):
    """Water, fat, field. ``|W + c F|^2 = |s|^2`` twice and ``x y = z^2`` in ``x = W^2, y = F^2,
    z = W F``, as polynomials in ``y`` solved by ``np.roots``; windows as sums of a padded table."""
    c, _ = modulation(te)
    s = s.astype(np.complex128)
    p = np.abs(s) ** 2
    lhs = np.array([[1, 2 * c[0].real], [1, 2 * c[1].real]])
    const = np.linalg.solve(lhs, p.reshape(2, -1)).reshape(2, *p.shape[1:])  # x, z at y = 0
    slope = np.linalg.solve(lhs, -(np.abs(c) ** 2))
    phasors = np.zeros((2, *p.shape[1:]), complex)
    for v in np.ndindex(p.shape[1:]):
        x, z = (np.poly1d([slope[k], const[k][v]]) for k in (0, 1))
        roots = np.roots((z * z - x * np.poly1d([1, 0])).coeffs)
        for k, y2 in enumerate(sorted(np.maximum(roots.real, 0), reverse=True)):
            w, f = np.sqrt(max(x(y2), 0)), np.sqrt(y2)
            u = s[1][v] * np.conj(s[0][v]) / ((w + f * c[1]) * np.conj(w + f * c[0]))
            phasors[k][v] = np.sqrt(p[0][v] * p[1][v]) * u / abs(u)

    def box(x, r):
        t = np.pad(x, r).cumsum(0).cumsum(1)
        t = np.pad(t, ((1, 0), (1, 0)))
        k = 2 * r + 1
        return t[k:, k:] - t[:-k, k:] - t[k:, :-k] + t[:-k, :-k]

    chosen = np.where(phasors[0].real >= phasors[1].real, *phasors)
    while window:
        for _ in range(2):
            g = box(chosen, window).conj()
            chosen = np.where((phasors[0] * g).real >= (phasors[1] * g).real, *phasors)
        window //= 2
    turn = np.angle(box(chosen, smooth))
    lhs = np.array([[1, c[0]], [1, c[1]]])
    rhs = np.stack([s[0], s[1] * np.exp(-1j * turn)])
    water, fat = np.linalg.solve(lhs, rhs.reshape(2, -1)).reshape(rhs.shape)
    return water, fat, turn / (2 * np.pi * (te[1] - te[0]) * 1e-3)


@pytest.mark.parametrize("te", TES)
def test_it_is_the_numpy_reference(te):
    s, *_, body = phantom(te, noise=20.0, n=48)
    s = s.astype(np.complex64)
    got, (water, fat, b0) = numpy_maps(solve(s, te, sigma=20.0)), reference(s, te)
    ok = got["valid"] > 0
    assert ok[body].mean() > 0.97
    for key, want in (("water", water), ("fat", fat), ("b0", b0)):
        assert np.abs(got[key] - want)[ok].max() < 3e-6 * np.abs(want[ok]).max(), key
    # A reference that knows nothing of the data must not pass.
    other = reference(np.roll(s, 5, -1), te)[0]
    assert np.abs(got["water"] - other)[ok].max() > 0.1 * np.abs(other[ok]).max()


@pytest.mark.parametrize("te", TES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_phantom_is_separated_without_noise(te, seed):
    """With the phasor unsmoothed the planted maps come back to rounding."""
    s, ff, f, body = phantom(te, seed=seed)
    got = numpy_maps(solve(s, te, sigma=1e-3, smooth=0))
    assert (got["valid"][body] == 1).all() and (got["valid"][~body] == 0).all()
    # Where |W + c F| is stationary in W : F, the ratio is known to the root of the rounding only.
    off = np.abs(got["fat_fraction"] - ff)[body]
    assert off.max() < 5e-3 and np.median(off) < 1e-5
    assert np.abs(got["b0"] - f)[body].max() < 1.0
    assert np.isnan(got["water"][~body]).all() and np.isnan(got["b0"][~body]).all()


@pytest.mark.parametrize("te", TES)
@pytest.mark.parametrize("sigma", [1e-6, 1.0, 1e6])
def test_noise_is_not_valid_and_tissue_is(te, sigma):
    snr = 40
    s, ff, f, body = phantom(te, noise=1.0, m0=snr, seed=3)
    got = numpy_maps(solve(sigma * s, te, sigma=sigma))
    assert got["valid"][~body].mean() < 0.01
    ok = body & (got["valid"] > 0)
    assert ok.sum() > 0.97 * body.sum()
    off = (got["fat_fraction"] - ff)[ok]
    print(f"te {te}: median {np.median(off):+.4f}, spread {np.median(np.abs(off)):.4f}")
    assert abs(np.median(off)) < 0.02
    assert (np.abs(off) > 0.4).mean() < 2e-3  # swaps
    assert abs(np.median((got["b0"] - f)[ok])) < 1.0


def test_the_windows_remove_swaps():
    te = TES[0]
    s, ff, _, body = phantom(te, field=400.0, noise=25.0)
    share = lambda **kw: (  # noqa: E731
        np.abs(numpy_maps(solve(s, te, sigma=25.0, max_residual=1e6, **kw))["fat_fraction"] - ff)[
            body
        ]
        > 0.4
    ).mean()
    none, own = share(window=0), share()
    print(f"swapped voxels: {none:.3f} without windows, {own:.4f} with")
    assert none > 0.02 and own < 1e-3


def test_r2star_scales_the_echoes_back():
    te, rate = (2.4, 3.6), 0.05
    s, ff, _, body = phantom(te, r2star=rate)
    right = numpy_maps(solve(s, te, sigma=1e-3, smooth=0, r2star=rate))
    left = numpy_maps(solve(s, te, sigma=1e-3, smooth=0))
    assert np.abs(right["fat_fraction"] - ff)[body].max() < 5e-3
    assert np.median(np.abs(left["fat_fraction"] - ff)[body]) > 0.01
    water = 1000 * (1 - ff)
    assert np.abs(np.abs(right["water"]) - water)[body].max() < 6


def test_an_item_is_solved_alone_or_in_a_batch_alike_and_silence_is_reported():
    te = TES[1]
    a, b = phantom(te, noise=20.0)[0], phantom(te, noise=9.0, seed=5, m0=300.0)[0]
    both, one = solve(np.stack([a, b, 0 * a]), te, sigma=9.0), solve(b, te, sigma=9.0)
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key
    assert both.status() == ["converged", "converged", "no_signal"]
    want = one.outputs["valid"].double().mean()
    assert one.info["valid_share"].item() == pytest.approx(want.item())


def test_the_scale_of_the_amplitudes_does_not_matter():
    te, f32 = TES[0], lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    s = phantom(te, noise=20.0, n=48)[0]
    arrays = {"te": f32(te), "fat_frequency": f32(PEAKS_HZ), "fat_amplitude": f32(2 * PEAKS_A)}
    one, two = numpy_maps(solve(s, te)), numpy_maps(solve(s, te, arrays=arrays))
    for key, want in one.items():
        np.testing.assert_allclose(two[key], want, rtol=1e-6, atol=1e-3, err_msg=key)
    with pytest.raises(ValueError, match="fat_amplitude must be"):
        solve(s, te, arrays=arrays | {"fat_amplitude": -f32(PEAKS_A)})


def test_refusals():
    te = TES[0]
    s = phantom(te, n=16)[0]
    with pytest.raises(ValueError, match="needs an image series"):
        solve(s[[0, 1, 1]], (1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="te must hold"):
        solve(s, (1.15, 1.15))
    with pytest.raises(ValueError, match="dixon_two_point"):
        solve(s, te, window=1000)
    with pytest.raises(ValueError, match="noise_sigma"):
        solve(s, te, sigma=0.0)
    with pytest.raises(ValueError, match="significance"):
        solve(s, te, significance=1.0)
    lone = {"te": torch.tensor([1.15, 2.3]), "fat_frequency": torch.tensor([-430.0])}
    with pytest.raises(ValueError, match="fat_amplitude"):
        solve(s, te, arrays=lone)


@CUDA
@pytest.mark.parametrize("te", TES)
def test_on_cuda_is_the_host(te):
    a, b = phantom(te, noise=20.0)[0], phantom(te, field=250.0, noise=30.0, seed=5, m0=300.0)[0]
    x = np.stack([a, b])[..., :80]
    host, dev = solve(x, te, sigma=20.0).outputs, solve(x, te, "cuda", sigma=20.0).outputs
    assert 0.1 < host["valid"].mean() < 0.9
    for key, want in host.items():
        got = dev[key].cpu()
        assert torch.equal(got.isnan(), want.isnan()), key
        want, got = want.nan_to_num(), got.nan_to_num()
        assert (got - want).abs().max() <= 2e-7 * want.abs().max(), key
