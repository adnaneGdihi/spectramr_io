"""``solver:irgnm_t1``: planted Look-Locker series, a NumPy Gauss-Newton, noise, refusals, CUDA."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import gpu, solvers

cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
RATIO = 0.6  # mss / m0 = T1* / T1


def fft(x, inverse=False):
    x = np.fft.ifftshift(x, (-2, -1))
    x = (np.fft.ifft2 if inverse else np.fft.fft2)(x, norm="ortho")
    return np.fft.fftshift(x, (-2, -1))


def problem(h=48, w=40, frames=16, coils=4, share=0.5, noise=0.0, seed=0):
    """``(kspace, mask, maps, ti_ms, object, t1_ms, m0)``."""
    g = np.random.default_rng(seed)
    y, x = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    obj = (x**2 / 0.7 + y**2 / 0.8) < 1
    t1 = 0.6 + 0.5 * (x > 0) + 0.3 * (y > 0.2)
    m0 = obj * np.exp(0.7j * x)
    mss = RATIO * m0
    ti = np.linspace(0.05, 3.0, frames)
    series = (mss - (mss + m0) * np.exp(-ti[:, None, None] * obj / (RATIO * t1))) * obj
    maps = np.stack(
        [
            np.exp(-((x - a) ** 2 + (y - b) ** 2) / 3) * np.exp(1j * (a * x + b * y))
            for a, b in ((-1, -1), (1, -1), (-1, 1), (1, 1))
        ]
    )[:coils]
    maps /= np.sqrt((np.abs(maps) ** 2).sum(0))
    mask = np.zeros((frames, h, w))
    for k in range(frames):
        lines = g.random(w) < share
        lines[w // 2 - 3 : w // 2 + 3] = True
        mask[k] = lines[None]
    k = fft(maps[None] * series[:, None])
    k = k + noise * (g.standard_normal(k.shape) + 1j * g.standard_normal(k.shape))
    return mask[:, None] * k, mask, maps, 1e3 * ti, obj, 1e3 * t1, m0


def solve(k, mask, maps, ti, device="cpu", **kw):

    def t(a, dtype):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    return solvers.solve(
        "irgnm_t1",
        t(k, torch.complex64),
        mask=t(mask, torch.float32),
        maps=t(maps[None], torch.complex64),
        arrays={"ti": t(ti, torch.float32)},
        **kw,
    )


def reference(k, mask, maps, ti, steps=12, alpha=1.0, q=0.5):
    """The same iteration in float64 NumPy: ``u = (mss, m0, r)`` about ``(0, 0, 1.5 / s)``."""
    t = 1e-3 * ti[:, None, None]

    def encode(s):
        return mask[:, None] * fft(maps[None] * s[:, None])

    def back(d):
        return (maps[None].conj() * fft(mask[:, None] * d, True)).sum(1)

    zero_filled = back(k)
    scale = 0.5 * np.sqrt(zero_filled[:].size) / np.linalg.norm(zero_filled)
    data = k * scale
    u = np.zeros((3, *mask.shape[1:]), complex)
    base = np.zeros_like(u)
    base[2] = 1.5
    for _ in range(steps):
        a, b, r = (base + u)[0], (base + u)[1], np.clip((base + u)[2].real, 0, 20)
        e = np.exp(-t * r)
        jacobian = (1 - e, -e, (a + b) * t * e)

        def jvp(d, j=jacobian):
            return encode(j[0] * d[0] + j[1] * d[1] + j[2] * d[2].real)

        def vjp(d, j=jacobian):
            g = back(d)
            last = (j[2].conj() * g).sum(0).real + 0j
            return np.stack([(j[0].conj() * g).sum(0), (j[1].conj() * g).sum(0), last])

        rhs = vjp(data - encode(a - (a + b) * e)) - alpha * u
        du, res, p = np.zeros_like(u), rhs.copy(), rhs.copy()
        rr = first = np.vdot(res, res).real
        for _ in range(30):
            mp = vjp(jvp(p)) + alpha * p
            step = rr / np.vdot(p, mp).real
            du += step * p
            res -= step * mp
            new = np.vdot(res, res).real
            if new <= 0.01 * first:
                break
            p, rr = res + new / rr * p, new
        u += du
        alpha *= q
    a, b, r = (base + u)[0], (base + u)[1], np.clip((base + u)[2].real, 0, 20)
    return 1e3 * (b / a).real / r, b / scale


def error(out, t1, obj):
    valid = out.outputs["valid"].cpu().numpy().astype(bool)
    got = out.outputs["t1"].cpu().numpy()
    both = valid & obj
    return both.sum() / obj.sum(), np.abs(got[both] / t1[both] - 1)


@pytest.mark.parametrize("share", [1.0, 0.5])
def test_planted_maps_are_recovered(share):
    k, mask, maps, ti, obj, t1, m0 = problem(share=share)
    out = solve(k, mask, maps, ti)
    valid, err = error(out, t1, obj)
    print(f"share {share}: valid {valid:.3f}, median {np.median(err):.1e}, max {err.max():.1e}")
    assert valid > 0.999
    assert np.median(err) < 2e-3 and err.max() < 2e-2
    inside = out.outputs["valid"].numpy().astype(bool) & obj
    assert np.abs(out.outputs["m0"].numpy() - m0)[inside].max() < 2e-2


@pytest.mark.parametrize("kw", [{}, {"alpha0": 30.0, "q": 0.7}])
def test_it_is_the_reference_gauss_newton(kw):
    """The defaults are ``alpha0 = 1``, ``q = 0.5``; both reach the iteration."""
    k, mask, maps, ti, obj, t1, _ = problem(noise=0.01)
    out = solve(k, mask, maps, ti, **kw)
    want_t1, want_m0 = reference(k, mask, maps, ti, alpha=kw.get("alpha0", 1.0), q=kw.get("q", 0.5))
    valid, _ = error(out, t1, obj)
    inside = out.outputs["valid"].numpy().astype(bool) & obj
    got = out.outputs["t1"].numpy()
    worst = np.abs(got[inside] / want_t1[inside] - 1)
    print(f"vs NumPy: median {np.median(worst):.1e}, max {worst.max():.1e}")
    assert valid > 0.99 and np.median(worst) < 1e-5 and worst.max() < 1e-4
    assert np.abs(out.outputs["m0"].numpy() - want_m0)[inside].max() < 1e-4


def test_the_data_scale_does_not_matter():
    k, mask, maps, ti, *_ = problem(noise=0.01)
    one, big = solve(k, mask, maps, ti), solve(1e4 * k, mask, maps, ti)
    assert torch.equal(one.outputs["valid"], big.outputs["valid"])
    ok = one.outputs["valid"] > 0
    torch.testing.assert_close(big.outputs["t1"][ok], one.outputs["t1"][ok], rtol=1e-2, atol=0)
    torch.testing.assert_close(
        big.outputs["m0"][ok], 1e4 * one.outputs["m0"][ok], rtol=1e-2, atol=0
    )


def test_noise_alone_is_not_valid():
    g = np.random.default_rng(1)
    k, mask, maps, ti, *_ = problem()
    k = mask[:, None] * (g.standard_normal(k.shape) + 1j * g.standard_normal(k.shape))
    share = float(solve(k, mask, maps, ti).outputs["valid"].mean())
    print(f"noise voxels valid: {share:.4f}")
    assert share < 0.01


def test_an_item_stands_alone():
    a, b = problem(noise=0.01, seed=0), problem(noise=0.02, seed=0)
    mask, maps, ti = a[1], a[2], a[3]
    both = solve(np.stack([a[0], b[0]]), mask, maps, ti)
    for item, k in enumerate((a[0], b[0])):
        alone = solve(k, mask, maps, ti)
        ok = alone.outputs["valid"] > 0
        assert torch.equal(alone.outputs["valid"], both.outputs["valid"][item])
        torch.testing.assert_close(
            both.outputs["t1"][item][ok], alone.outputs["t1"][ok], rtol=1e-3, atol=0
        )


def test_low_snr_signal_stays_valid():
    """Fails for a ``margin`` several times the default."""
    k, mask, maps, ti, obj, t1, _ = problem(share=1.0, frames=8, noise=0.15)
    default, _ = error(solve(k, mask, maps, ti), t1, obj)
    strict, _ = error(solve(k, mask, maps, ti, margin=16.0), t1, obj)
    print(f"low SNR: valid {default:.3f}, at margin 16 {strict:.3f}")
    assert default > 0.95 > strict


def test_an_item_of_zeros_has_no_signal():
    k, mask, maps, ti, *_ = problem(noise=0.01)
    both = solve(np.stack([0 * k, k]), mask, maps, ti)
    print(both.status())
    assert not any(v[0].any() for v in both.outputs.values())
    assert both.status()[0] == "no_signal" != both.status()[1]
    alone = solve(k, mask, maps, ti)
    assert torch.equal(alone.outputs["valid"], both.outputs["valid"][1])


@pytest.mark.parametrize(
    "bad", [{"t1_min": 100.0, "t1_max": 50.0}, {"significance": 1.0}, {"newton_steps": 0}]
)
def test_bad_options_are_refused(bad):
    k, mask, maps, ti, *_ = problem(frames=4)
    with pytest.raises(ValueError):
        solve(k, mask, maps, ti, **bad)


@pytest.mark.parametrize("ti", [np.full(4, 100.0), np.linspace(50, 500, 5)])
def test_bad_inversion_times_are_refused(ti):
    k, mask, maps, *_ = problem(frames=4)
    with pytest.raises(ValueError):
        solve(k, mask, maps, ti)


@cuda
def test_the_device_is_the_host():
    k, mask, maps, ti, *_ = problem(noise=0.01)
    host, device = solve(k, mask, maps, ti), solve(k, mask, maps, ti, device="cuda")
    assert torch.equal(host.outputs["valid"], device.outputs["valid"].cpu())
    ok = host.outputs["valid"] > 0
    torch.testing.assert_close(
        device.outputs["t1"].cpu()[ok], host.outputs["t1"][ok], rtol=1e-2, atol=0
    )
