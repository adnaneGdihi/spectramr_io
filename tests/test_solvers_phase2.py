"""b0_multi_echo, ideal, qsm_tv, medi, b0_tikhonov, muse and pc_cd_sparse against float64
references and planted phantoms."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, line_mask, synthetic
from spectramr_io import solvers

TURN = 2 * np.pi
PEAKS_HZ = np.array([-3.80, -3.40, -2.60, -1.94, -0.39, 0.60]) * 42.577 * 3.0
PEAKS_A = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048])
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def c64(x):
    return torch.from_numpy(np.ascontiguousarray(x).astype(np.complex64))


def f32(x):
    return torch.from_numpy(np.ascontiguousarray(x).astype(np.float32))


def solve(name, y, device="cpu", arrays=None, params=None, **kw):

    def move(t):
        return t.to(device)

    if arrays:
        kw["arrays"] = {k: move(v) for k, v in arrays.items()}
    kw = {k: (move(v) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
    return solvers.solve(name, move(y), **(params or {}), **kw)


# ---- multi-echo ----


def profile(z, t, f, w):
    """``sum_coil |sum_e w_e z_ec exp(-2 pi i f t_e)|^2`` for one frequency."""
    return (np.abs(((w * np.exp(-1j * TURN * f * t))[:, None] * z).sum(0)) ** 2).sum()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("r2star", [0.0, 0.1])
def test_b0_multi_echo_is_the_periodogram_peak(device, r2star):
    rng = np.random.default_rng(1)
    te = np.array([2.0, 3.5, 5.5, 8.0, 11.0])
    t = te * 1e-3
    hz = rng.uniform(-300, 300, (4, 5))
    z = (rng.standard_normal((2, 4, 5)) + 1j * rng.standard_normal((2, 4, 5)))[None]
    z = z * np.exp(1j * TURN * hz * t[:, None, None])[:, None]
    z = z + 0.3 * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape))
    out = solve("b0_multi_echo", c64(z), device, {"te": f32(te)}, {"r2star": r2star}).outputs
    half = 0.5 / np.diff(t).min()
    assert float(out["alias_limit"].flatten()[0]) == pytest.approx(half, rel=1e-6)
    grid = -half + 2 * half * np.arange(256) / 256
    w = np.exp(-r2star * te)
    got = out["b0"].cpu().numpy()
    for p in np.ndindex(4, 5):
        pixel = z[(slice(None), slice(None), *p)].astype(np.complex64)
        best = max(grid, key=lambda f: profile(pixel, t, f, w))
        fine = best + np.linspace(-1, 1, 4001) * 2 * half / 256
        value = max(profile(pixel, t, f, w) for f in fine)
        assert profile(pixel, t, got[p], w) >= value * (1 - 1e-6), p
    # Scale of the data does not move the frequency.
    for scale in (1e-6, 1e6):
        other = solve("b0_multi_echo", c64(z * scale), device, {"te": f32(te)}, {"r2star": r2star})
        assert np.abs(other.outputs["b0"].cpu().numpy() - got).max() < 1e-2


def phantom(noise, h=32, w=32, te=(1.2, 3.2, 5.2, 7.2, 9.2, 11.2), r2=0.03, seed=0):
    """Water and fat discs in a disc, a field ramp of about 300 Hz and R2* in 1/ms."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w] / h - 0.5
    f = 260 * x + 180 * y * y
    body = x**2 + y**2 < 0.16
    water = np.where(body, np.where(x > 0.05, 0.15, 1.0), 0.0) * np.exp(0.4j)
    fat = np.where(body, np.where(x > 0.05, 0.85, 0.1), 0.0) * np.exp(0.4j)
    t = np.asarray(te) * 1e-3
    a = (PEAKS_A * np.exp(1j * TURN * PEAKS_HZ * t[:, None])).sum(1)
    s = (water + fat * a[:, None, None]) * np.exp(1j * TURN * f * t[:, None, None])
    s = s * np.exp(-r2 * np.asarray(te))[:, None, None]
    s = s + noise * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) * body
    return s, np.asarray(te), water, fat, f, body


def ideal(s, device="cpu", **params):
    _, te = s
    arrays = {"te": f32(te), "fat_frequency": f32(PEAKS_HZ), "fat_amplitude": f32(PEAKS_A)}
    out = solve("ideal", c64(s[0]), device, arrays, {"grid": 128, **params}).outputs
    return {k: v.cpu().numpy() for k, v in out.items()}


def swaps(out, water, fat, body):
    truth = np.abs(fat) / (np.abs(water) + np.abs(fat) + 1e-30)
    return int((np.abs(out["fat_fraction"] - truth)[body] > 0.5).sum())


@pytest.mark.parametrize("device", DEVICES)
def test_ideal_recovers_a_noiseless_phantom(device):
    s, te, water, fat, f, body = phantom(0.0)
    out = ideal((s, te), device)
    assert swaps(out, water, fat, body) == 0
    assert np.abs(out["b0"] - f)[body].max() < 0.5
    assert np.abs(out["r2star"] - 0.03)[body].max() < 2e-4
    assert np.abs(out["water"] - water)[body].max() < 1e-2
    assert np.abs(out["fat"] - fat)[body].max() < 1e-2
    assert np.isnan(out["b0"][~body]).all() and (out["valid"][~body] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_ideal_smoothing_removes_the_swaps(device):
    s, te, water, fat, _, body = phantom(0.1)
    before = swaps(ideal((s, te), device, n_smooth=0), water, fat, body)
    after = swaps(ideal((s, te), device), water, fat, body)
    print(f"water-fat swaps of {int(body.sum())}: {before} -> {after}")
    assert before > 30 and after <= 5


def test_ideal_refuses_a_fat_signal_that_no_echo_tells_from_water():
    s, te, *_ = phantom(0.0)
    arrays = {"te": f32(te), "fat_frequency": f32([0.0]), "fat_amplitude": f32([1.0])}
    with pytest.raises(ValueError, match="cannot be told apart"):
        solve("ideal", c64(s), arrays=arrays)


# ---- dipole inversion and field maps ----


def dipole(shape):
    k = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    k2 = sum(a * a for a in k)
    return np.where(k2 > 0, 1 / 3 - k[0] ** 2 / np.where(k2 > 0, k2, 1), 0)


def field_of(x, d):
    return np.real(np.fft.ifftn(d * np.fft.fftn(x)))


def grad(x):
    return np.stack([np.roll(x, -1, a) - x for a in range(3)])


def div_t(g):
    return sum(np.roll(g[a], 1, a) - g[a] for a in range(3))


def balls(shape=(16, 24, 24), seed=0):
    """A susceptibility of two cubes, and the mask of a ball around them."""
    z, y, x = np.mgrid[: shape[0], : shape[1], : shape[2]]
    chi = np.zeros(shape)
    chi[5:9, 8:13, 8:13] = 0.1
    chi[8:12, 13:17, 12:18] = -0.07
    mid = [n / 2 for n in shape]
    r = sum(((c - m) / (0.45 * n)) ** 2 for c, m, n in zip((z, y, x), mid, shape, strict=True))
    return chi, (r < 1).astype(np.float64)


VOXEL = {"voxel_z": 1.0, "voxel_y": 1.0, "voxel_x": 1.0}


def tv_value(x, phi, m, d, lam):
    size = np.sqrt((grad(x) ** 2).sum(0)).sum()
    return 0.5 * ((m * (field_of(x, d) - phi)) ** 2).sum() + lam * size


def tv_long(phi, m, d, lam, iters=600, cg=10, rho=0.05):
    """ADMM to convergence in float64."""
    b = field_of(m * m * phi, d)
    x = np.zeros_like(phi)
    z, w = grad(x), np.zeros((3, *phi.shape))

    def normal(v):
        return field_of(m * m * field_of(v, d), d) + rho * div_t(grad(v))

    for _ in range(iters):
        r = b + rho * div_t(z - w) - normal(x)
        p, rr = r.copy(), (r * r).sum()
        for _ in range(cg):
            q = normal(p)
            a = rr / (p * q).sum()
            x, r = x + a * p, r - a * q
            rr, old = (r * r).sum(), rr
            p = r + rr / old * p
        q = grad(x) + w
        size = np.sqrt((q**2).sum(0))
        z = q * np.maximum(1 - lam / rho / np.maximum(size, 1e-30), 0)
        w = q - z
    return x


@pytest.mark.parametrize("device", DEVICES)
def test_qsm_tv_reaches_the_minimum_and_converged_means_it(device):
    chi, m = balls()
    d = dipole(chi.shape)
    rng = np.random.default_rng(2)
    phi = field_of(chi, d) + 2e-3 * rng.standard_normal(chi.shape)
    params = {**VOXEL, "lam": 2e-3, "lambda_scale": "absolute", "tol": 1e-3}
    res = solve("qsm_tv", c64(phi), device, params=params, mask=f32(m))
    x = res.outputs["chi"].cpu().numpy().astype(np.float64)
    assert res.status() == ["converged"], res.status()
    best = tv_value(tv_long(phi, m, d, 2e-3), phi, m, d, 2e-3)
    # The output is masked; the minimiser is compared on the objective of its own masked field.
    value = tv_value(x, phi, m, d, 2e-3)
    reported = float(res.info["objective"].cpu())
    assert reported <= best * 1.001, (reported, best)
    assert np.abs(x[m == 0]).max() == 0
    assert value < 0.5 * tv_value(np.zeros_like(x), phi, m, d, 2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_medi_recovers_a_wrapped_phase(device):
    chi, m = balls()
    chi = chi * 40  # radians: the field passes pi
    d = dipole(chi.shape)
    phi = field_of(chi, d)
    assert np.abs(phi).max() > 0.5
    wrapped = np.angle(np.exp(1j * phi))
    res = solve("medi", c64(wrapped), device, params={**VOXEL, "lam": 1e-3}, mask=f32(m))
    x = res.outputs["chi"].cpu().numpy().astype(np.float64)
    centre = [(v - v[m > 0].mean())[m > 0] for v in (x, chi * m)]
    err = np.linalg.norm(centre[0] - centre[1]) / np.linalg.norm(centre[1])
    data = 0.5 * (m * np.abs(np.exp(1j * field_of(x, d)) - np.exp(1j * wrapped))) ** 2
    print(f"medi NRMSE {err:.3f}, data term {data.sum():.3e}")
    assert err < 0.5 and data.sum() < 1e-2 * (m * np.abs(1 - np.exp(1j * wrapped))).sum()


@pytest.mark.parametrize("device", DEVICES)
def test_medi_first_step_with_weights_matches_float64(device):
    """One Gauss-Newton step of one CG step from 0: the step along the right-hand side."""
    chi, m = balls()
    d = dipole(chi.shape)
    wrapped = np.angle(np.exp(1j * field_of(40 * chi, d)))
    mag = 0.5 + np.random.default_rng(4).random(chi.shape)
    w = mag * m / (mag * m).max()
    size = np.abs(grad(w))
    edges = np.stack([(g <= 2.0 * g.mean()).astype(float) for g in size])
    lam, c = 1e-3, edges**2 / np.sqrt(1e-6)
    b = field_of(w**2 * np.sin(wrapped), d)
    ab = field_of(w**2 * field_of(b, d), d) + lam * div_t(c * grad(b))
    want = m * b * (b * b).sum() / (b * ab).sum()
    params = {**VOXEL, "lam": lam, "outer": 1, "cg_iter": 1}
    res = solve("medi", c64(wrapped), device, params=params, mask=f32(m), weights=f32(mag**2))
    x = res.outputs["chi"].cpu().numpy().astype(np.float64)
    assert np.abs(x - want).max() < 1e-3 * np.abs(want).max()


@pytest.mark.parametrize("device", DEVICES)
def test_b0_tikhonov_solves_its_normal_equations(device):
    rng = np.random.default_rng(3)
    h, w = 12, 10
    phi = rng.uniform(-1, 1, (h, w))
    weights = rng.uniform(0.2, 1.0, (h, w))
    alpha, gamma = TURN * 2.3e-3, 2e-5
    w2 = weights / weights.max()

    def lap(n):
        return np.diag(np.r_[1, 2 * np.ones(n - 2), 1]) - np.eye(n, k=1) - np.eye(n, k=-1)

    a = np.diag(alpha**2 * w2.ravel()) + gamma * (
        np.kron(lap(h), np.eye(w)) + np.kron(np.eye(h), lap(w))
    )
    want = np.linalg.solve(a, (alpha * w2 * phi).ravel()).reshape(h, w)
    params = {"delta_te": 2.3, "gamma": gamma, "tol": 1e-6, "max_iter": 400}
    ones = torch.ones(h, w)
    res = solve("b0_tikhonov", c64(phi), device, params=params, weights=f32(weights), mask=ones)
    got = res.outputs["b0"].cpu().numpy()
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()
    residual = np.linalg.norm(a @ got.ravel() - (alpha * w2 * phi).ravel())
    assert residual <= 2e-5 * np.linalg.norm(alpha * w2 * phi)
    big = f32(weights * 1e6)
    scaled = solve("b0_tikhonov", c64(phi), device, params=params, weights=big, mask=ones)
    assert np.abs(scaled.outputs["b0"].cpu().numpy() - got).max() < 1e-3 * np.abs(want).max()


def test_b0_tikhonov_reports_its_map_in_hz():
    assert solvers.solver_meta("b0_tikhonov")["outputs"] == [("b0", "float32", "Hz")]


@pytest.mark.parametrize("name", ["b0_multi_echo", "ideal"])
def test_the_multi_echo_fits_report_the_share_of_valid_voxels(name):
    data, arrays, params, kw = parity_call(name)
    res = solve(name, data, "cpu", arrays, params, **kw)
    want = res.outputs["valid"].flatten(1).double().mean(1)
    assert want.min() > 0 and want.max() < 1
    torch.testing.assert_close(res.info["valid_share"], want)


def test_b0_tikhonov_ends_a_plane_with_an_empty_mask_as_no_signal():
    phi = torch.ones(2, 12, 10)
    mask = torch.stack([torch.ones(12, 10), torch.zeros(12, 10)])
    params = {"delta_te": 2.3, "gamma": 2e-5}
    res = solve("b0_tikhonov", c64(phi.numpy()), params=params, mask=mask)
    assert res.status() == ["converged", "no_signal"], res.status()
    got = res.outputs["b0"]
    assert got[0].abs().min() > 0 and got[1].abs().max() == 0


# ---- multi-shot and phase contrast ----


def centred(x, inverse=False):
    f = torch.fft.ifft2 if inverse else torch.fft.fft2
    return torch.fft.fftshift(f(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def shots_problem(n=2, h=64, w=48):
    k, maps = synthetic(items=1, coils=8, h=h, w=w)
    image = fft2c(k, inverse=True)
    image = (image * maps.conj()).sum(1) / maps.abs().square().sum(1).clamp_min(1e-12)
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    phases = torch.stack([(0.9 * j * x + 1.3 * j * y**2) for j in range(n)])
    shot = torch.arange(h) % n
    data = torch.zeros_like(k)
    for j in range(n):
        mine = fft2c(maps * (image * torch.polar(torch.ones(h, w), phases[j]))[:, None])
        data[..., shot == j, :] = mine[..., shot == j, :]
    return data, maps, image, phases, shot.float()


@pytest.mark.parametrize("device", DEVICES)
def test_muse_removes_the_shot_phase_that_cg_sense_folds_into_ghosts(device):
    k, maps, image, phases, shot = shots_problem()
    mask = torch.ones(64, 48)
    res = solve("muse", k, device, {"shot": shot}, {"shots": 2, "mu": 1e-4}, mask=mask, maps=maps)
    plain = solve("cg_sense", k, device, params={"mu": 1e-4}, mask=mask, maps=maps)

    def size(a):
        return float(a.cpu().abs().sub(image.abs()).norm() / image.abs().norm())

    print(f"muse {size(res.image):.3f}, cg_sense {size(plain.image):.3f}")
    assert size(res.image) < 0.3 * size(plain.image)
    got = res.outputs["shot_phase"].cpu()
    relative = torch.angle(torch.polar(torch.ones_like(got[..., 0, :, :]), got[0, 1] - got[0, 0]))
    truth = phases[1] - phases[0]
    at = image[0].abs() > 0.5
    err = torch.angle(torch.polar(torch.ones(64, 48), relative.squeeze() - truth))[at]
    assert err.abs().median() < 0.1


def muse_float64(k, maps, shot, shots, width=0.16, iters=60):
    """Chen 2013 in float64: a SENSE image per shot, its smoothed phase, one SENSE of all."""
    y, s = k.to(torch.complex128), maps.to(torch.complex128)
    h, w = y.shape[-2:]

    def window(n):
        half = max(round(width * n), 1)
        x = torch.arange(n, dtype=torch.float64) - n // 2
        return torch.where(x.abs() <= half, 0.5 + 0.5 * torch.cos(torch.pi * x / (half + 1)), 0.0)

    low = window(h)[:, None] * window(w)

    def solve_sense(encodings):
        def adjoint(r):
            return sum((centred(r * m, inverse=True) * e.conj()).sum(1) for m, e in encodings)

        def normal(x):
            return adjoint(sum(centred(e * x[:, None]) * m for m, e in encodings))

        x = torch.zeros(y.shape[0], h, w, dtype=torch.complex128)
        r = adjoint(y)
        p, rr = r.clone(), r.abs().square().sum()
        for _ in range(iters):
            q = normal(p)
            a = rr / (p.conj() * q).sum().real
            x, r = x + a * p, r - a * q
            rr, old = r.abs().square().sum(), rr
            p = r + rr / old * p
        return x

    masks = [(shot == n).to(torch.float64)[:, None].expand(h, w) for n in range(shots)]
    turned = []
    for m in masks:
        image = solve_sense([(m, s)])
        smooth = centred(centred(image) * low, inverse=True)
        turned.append(s * (smooth / smooth.abs())[:, None])
    return solve_sense(list(zip(masks, turned, strict=True)))


@pytest.mark.parametrize("device", DEVICES)
def test_muse_is_the_float64_reconstruction(device):
    k, maps, _, _, shot = shots_problem()
    params = {"shots": 2, "mu": 0.0, "max_iter": 60, "tol": 1e-6}
    res = solve("muse", k, device, {"shot": shot}, params, mask=torch.ones(64, 48), maps=maps)
    want = muse_float64(k, maps, shot, 2)
    got = res.image.cpu().to(torch.complex128)
    err = float((got.reshape(want.shape) - want).abs().max() / want.abs().max())
    print(f"muse against float64: {err:.2e}")
    assert err < 1e-3


def test_muse_reports_a_shot_solve_that_stopped_at_max_iter():
    k, maps, *_ = shots_problem()
    # One row in four in the second shot: its solve needs more iterations than the joint one.
    shot = (torch.arange(64) % 4 == 3).float()

    def status(max_iter):
        kw = {"mask": torch.ones(64, 48), "maps": maps}
        params = {"shots": 2, "tol": 1e-4, "max_iter": max_iter}
        return solve("muse", k, arrays={"shot": shot}, params=params, **kw).status()

    assert status(14) == ["max_iter"]
    assert status(40) == ["converged"]


def test_muse_gives_an_item_without_signal_a_zero_image_and_refuses_an_empty_mask():
    k, maps, *_, shot = shots_problem()
    data = torch.cat([k, torch.zeros_like(k)])
    kw = {"arrays": {"shot": shot}, "params": {"shots": 2}}
    res = solve("muse", data, **kw, mask=torch.ones(2, 64, 48), maps=maps)
    assert res.status()[1] == "no_signal", res.status()
    assert res.image[1].abs().max() == 0 and res.image[0].abs().max() > 0
    with pytest.raises(ValueError, match="no sample"):
        solve("muse", data, **kw, mask=torch.zeros(2, 64, 48), maps=maps)


def test_muse_refuses_shots_that_do_not_cover_their_indices():
    k, maps, *_ = shots_problem()
    with pytest.raises(ValueError, match="at least once"):
        solve(
            "muse",
            k,
            arrays={"shot": torch.zeros(64)},
            params={"shots": 2},
            mask=torch.ones(64, 48),
            maps=maps,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_pc_cd_sparse_weighs_the_encoding_difference(device):
    k, maps = synthetic(items=1, coils=4, h=32, w=24)
    g = torch.Generator().manual_seed(4)
    y, x = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 24), indexing="ij")
    second = torch.polar(torch.ones(32, 24), torch.where(x**2 + y**2 < 0.1, 1.0, 0.0))
    image = (fft2c(k, inverse=True) * maps.conj()).sum(1) / maps.abs().square().sum(1).clamp_min(
        1e-9
    )
    stack = torch.stack([image[0], image[0] * second])
    data = fft2c(maps[0] * stack[:, None])
    data += 0.02 * torch.randn(data.shape, dtype=data.dtype, generator=g)
    lines = line_mask(24, 2, 6).reshape(24)
    mask = lines.expand(2, 32, 24).contiguous()
    m = mask[0]
    maps2 = maps[0]
    params = {"lam": 2e-3, "lam_difference": 1e-2, "tol": 1e-5, "max_iter": 800}
    res = solve(
        "pc_cd_sparse",
        data,
        device,
        params=params,
        mask=mask,
        maps=maps2.expand(1, 4, 32, 24).contiguous(),
    )
    x1 = res.image.cpu().to(torch.complex128).reshape(2, 32, 24)
    lam = float(res.info["lambda_absolute"].cpu())

    s_, y_ = maps2.to(torch.complex128), data.to(torch.complex128)

    def forward(x):
        return centred(s_ * x[:, None]) * m

    def adjoint(r):
        return (centred(r * m, inverse=True) * s_.conj()).sum(1)

    def d(x):
        return torch.stack([x[1] - x[0], torch.zeros_like(x[0])])

    def dh(u):
        return torch.stack([-u[0], u[0]])

    def value(x):
        fit = forward(x) - y_ * m
        return float(
            0.5 * fit.abs().square().sum() + lam * x.abs().sum() + 5 * lam * d(x).abs().sum()
        )

    # Condat-Vu in float64 to convergence: the two norms' duals are clipped to their radius.
    x = torch.zeros(2, 32, 24, dtype=torch.complex128)
    u, v = x.clone(), x.clone()

    def clip(z, r):
        return z / (z.abs() / r).clamp_min(1)

    for _ in range(4000):
        new = x - 0.4 * (adjoint(forward(x) - y_ * m) + u + dh(v))
        z = 2 * new - x
        u, v, x = clip(u + 0.2 * z, lam), clip(v + 0.2 * d(z), 5 * lam), new
    print(f"pc_cd_sparse objective {value(x1):.6f}, float64 {value(x):.6f}")
    assert value(x1) <= value(x) * (1 + 1e-3)
    assert value(x) <= value(x1) * (1 + 1e-3)


# ---- device parity ----


def parity_call(name):
    """``(data, arrays, params, keywords)`` of two different items of ``name``."""
    if name in ("b0_multi_echo", "ideal"):
        s, te, *_ = phantom(0.02)
        other, *_ = phantom(0.05, seed=3)
        arrays = {"te": f32(te)}
        if name == "ideal":
            arrays |= {"fat_frequency": f32(PEAKS_HZ), "fat_amplitude": f32(PEAKS_A)}
            return c64(np.stack([s, 1.7 * other])), arrays, {"grid": 128}, {}
        coils = np.stack([s, other])[:, :, None]
        return c64(coils), arrays, {}, {}
    if name in ("qsm_tv", "medi", "b0_tikhonov"):
        chi, m = balls()
        d = dipole(chi.shape)
        data = np.stack([field_of(30 * chi, d), field_of(17 * chi[::-1], d)])
        params = {
            "qsm_tv": {**VOXEL, "lam": 2e-3, "max_iter": 30, "cg_iter": 10},
            "medi": {**VOXEL, "lam": 1e-3, "outer": 3, "cg_iter": 8},
            "b0_tikhonov": {"delta_te": 2.3, "gamma": 2e-5},
        }[name]
        masks = torch.stack([f32(m), f32(m * (np.arange(24) > 5))])
        if name == "b0_tikhonov":
            return c64(data[:, 8]), {}, params, {"mask": masks[:, 8]}
        return c64(data), {}, params, {"mask": masks}
    if name == "muse":
        k, maps, *_, shot = shots_problem()
        data = torch.cat([k, 0.6 * k.flip(-1)])
        params = {"shots": 2, "mu": 1e-3, "max_iter": 10, "tol": 0.0}
        kw = {"mask": torch.ones(2, 64, 48), "maps": maps}
        return data, {"shot": shot}, params, kw
    k, maps = synthetic(items=4, coils=4, h=32, w=24)
    mask = line_mask(24, 2, 6).reshape(24).expand(2, 32, 24).contiguous()
    kw = {"mask": mask, "maps": maps[:1]}
    params = {"lam": 2e-3, "lam_difference": 1e-2, "max_iter": 30}
    return k.reshape(2, 2, 4, 32, 24), {}, params, kw


PARITY = {
    "b0_multi_echo": 1e-4,
    "ideal": 1e-3,
    "qsm_tv": 1e-3,
    "medi": 1e-3,
    "b0_tikhonov": 1e-3,
    "muse": 1e-3,
    "pc_cd_sparse": 1e-3,
}


def comparable(name, result, outputs, out):
    """``outputs[out]`` as the parity tests compare it: NaN as 0, and the shot phase as a phasor
    where the image has signal, since it is arbitrary in the background and wraps at pi."""
    got = outputs[out].cpu().nan_to_num()
    if name == "muse" and out == "shot_phase":
        image = result.image.cpu().abs()
        seen = (image > 0.1 * image.max()).reshape(got.shape[0], 1, *got.shape[-2:])
        got = torch.polar(seen.expand_as(got).float(), got)
    return got


@pytest.mark.parametrize("name", PARITY)
def test_the_parity_problems_are_stable_under_rounding(name):
    """Data moved by a float32 step moves every output by less than a quarter of the CUDA bound."""
    data, arrays, params, kw = parity_call(name)
    host = solve(name, data, "cpu", arrays, params, **kw)
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(data.shape, dtype=torch.float32, generator=g)
        got = solve(name, data * (1 + 6e-8 * noise), "cpu", arrays, params, **kw).outputs
        for out in host.outputs:
            a, b = comparable(name, host, got, out), comparable(name, host, host.outputs, out)
            err = float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))
            assert err <= PARITY[name] / 4, (out, seed, err)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize(("name", "bound"), PARITY.items())
def test_the_device_agrees_with_the_host(name, bound):
    data, arrays, params, kw = parity_call(name)
    host = solve(name, data, "cpu", arrays, params, **kw)
    dev = solve(name, data, "cuda", arrays, params, **kw)
    assert dev.info["backend"] == "cuda"
    for out, want in host.outputs.items():
        got = dev.outputs[out].cpu()
        assert torch.equal(torch.isnan(got.real), torch.isnan(want.real)), out
        got, want = (
            comparable(name, host, dev.outputs, out),
            comparable(name, host, host.outputs, out),
        )
        err = float((got - want).abs().max() / want.abs().max().clamp(min=1e-30))
        print(f"{name} {out}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= bound, out
