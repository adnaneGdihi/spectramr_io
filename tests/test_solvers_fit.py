"""The voxelwise fits of ``spectramr_io.solvers`` on the host against NumPy in float64, gan_mri's
``fit_adc_loglinear`` and real M4Raw-shaped or qMRI data."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from _solver_problems import m4raw, rel
from spectramr_io import solvers


def images():
    """The magnitude of a real M4Raw slice, ``(256, 256)`` float32."""
    k, maps = m4raw((8,))
    img = solvers.solve("zero_filled", k, mask=torch.ones(1, 256), maps=maps).image[0]
    return img.abs()


def decay(base, times, rate, noise=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    clean = base * torch.exp(-times[:, None, None] * rate)
    return (clean + noise * torch.randn(clean.shape, generator=g)).abs().to(torch.complex64)


def lstsq(x, z, w):
    """Weighted least squares per voxel in float64: ``x (E, P)``, ``z`` and ``w`` ``(E, N)``."""
    sw = np.sqrt(w)
    return np.stack(
        [
            np.linalg.lstsq(x * sw[:, i : i + 1], z[:, i] * sw[:, i], rcond=None)[0]
            for i in range(z.shape[1])
        ],
        axis=1,
    )


def test_linfit_is_numpy_lstsq():
    g = np.random.default_rng(0)
    x = g.standard_normal((9, 4)).astype(np.float32)
    y = (g.standard_normal((9, 25, 40)) + 1j * g.standard_normal((9, 25, 40))).astype(np.complex64)
    out = solvers.solve("linfit", torch.from_numpy(y), arrays={"design": torch.from_numpy(x)})
    want = np.linalg.lstsq(
        x.astype(np.float64), y.reshape(9, -1).astype(np.complex128), rcond=None
    )[0]
    got = out.outputs["coefficients"].reshape(4, -1).numpy()
    assert np.abs(got - want).max() <= 1e-5
    res = np.linalg.norm(x @ want - y.reshape(9, -1), axis=0)
    assert np.abs(out.outputs["residual"].numpy().ravel() - res).max() <= 1e-5
    assert (out.outputs["valid"] == 1).all()


def test_t2_on_real_anatomy_is_the_weighted_fit():
    base = images()
    te = torch.arange(1, 9) * 12.0
    truth = 30 + 90 * base / base.max()
    y = decay(base, te, 1 / truth, noise=1e-3 * float(base.max()))
    out = solvers.solve("t2_loglin", y, arrays={"te": te}).outputs
    pick = (slice(60, 196, 9), slice(60, 196, 9))
    s = y.abs().numpy().astype(np.float64)[:, pick[0], pick[1]].reshape(8, -1)
    s = np.maximum(s, 1e-6 * s.max(0))
    x = np.stack([np.ones(8), -te.numpy()], 1).astype(np.float64)
    first = lstsq(x, np.log(s), s**2)
    second = lstsq(x, np.log(s), np.exp(2 * x @ first))
    for name, want in (("r2", second[1]), ("s0", np.exp(second[0]))):
        got = out[name][pick].numpy().ravel()
        ok = out["valid"][pick].numpy().ravel() == 1
        assert ok.mean() > 0.9
        assert np.abs(got[ok] / want[ok] - 1).max() <= 1e-5, name
    inside = base > 0.3 * base.max()
    assert (out["t2"][inside] / truth[inside] - 1).abs().median() < 0.02


def test_adc_is_gan_mri_fit_adc_loglinear():
    models = pytest.importorskip("spectramr.infrastructure.physics.signal_models.diffusion_models")
    base = images()
    b = torch.tensor([0.0, 200.0, 600.0, 1000.0])
    y = decay(base, b, 1e-3 * (1 + base / base.max()), noise=1e-3 * float(base.max()))
    out = solvers.solve("adc_loglin", y, arrays={"b_values": b}).outputs
    adc, log_s0 = models.fit_adc_loglinear(y.abs()[None].double(), b.double())
    assert (out["valid"] == 1).all()
    assert rel(out["adc"], adc[0, 0].float()) <= 1e-5
    assert rel(out["log_s0"], log_s0[0, 0].float()) <= 1e-5


def test_an_item_does_not_see_its_batch():
    base = images()[::4, ::4]
    te = torch.tensor([10.0, 30.0, 50.0])
    y = torch.stack([decay(base, te, 1 / (40 + 10 * i + base)) for i in range(3)])
    both = solvers.solve("t2_loglin", y, arrays={"te": te}).outputs
    one = solvers.solve("t2_loglin", y[1], arrays={"te": te}).outputs
    for k, v in one.items():
        assert torch.equal(both[k][1].nan_to_num(), v.nan_to_num()), k


GSM = Path(DB) / "external/qmri_bloch_inversion/raw"
MRF = Path(DB) / "external/mrf_100mt_optimum/extracted"
#: Zenodo 7654462, "T_INV [ms]: 30:250:2530" and "TR|TE [ms]: 8000|(15:40:455)".
TI = 30.0 + 250.0 * np.arange(11)
TE = 15.0 + 40.0 * np.arange(12)


def gsm(name, echoes):
    """Coil-combined magnitude ``(E, 128, 128)`` of a fully sampled gold-standard scan (CC BY
    4.0): every second pixel of the centre of the twofold readout-oversampled field of view."""
    path = GSM / f"{name}.cfl"
    if not path.is_file():
        pytest.skip(f"needs {path.name} under $SPECTRAMR_DATABASES")
    k = np.memmap(path, np.complex64, "r", shape=(echoes, 20, 256, 512))
    k = torch.from_numpy(np.array(k))
    img = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )
    return img.abs().square().sum(1).sqrt()[:, ::2, 128:384:2].contiguous()


def tensor32(a):
    return torch.from_numpy(np.asarray(a, np.float32))


def foreground(y, count):
    at = np.argwhere(y[0].numpy() > 0.25 * float(y[0].max()))
    return at[:: max(len(at) // count, 1)]


def test_t1_ir_on_the_gold_standard_scan_is_scipy_least_squares():
    optimize = pytest.importorskip("scipy.optimize")
    y = gsm("data_GSM_t1", 11)
    out = solvers.solve(
        "t1_ir", y.to(torch.complex64), arrays={"ti": tensor32(TI)}, data="magnitude"
    ).outputs
    worst = 0.0
    for i, j in foreground(y[-1:], 40):
        if not out["valid"][i, j]:
            continue
        z = y[:, i, j].numpy().astype(np.float64)

        def signed(p):
            return np.where(np.arange(11) < p, -z, z)

        fits = [
            optimize.least_squares(
                lambda c, p=p: signed(p) - c[0] - c[1] * np.exp(-TI / c[2]),
                [signed(p)[-1], signed(p)[0] - signed(p)[-1], start],
                x_scale=[z.max(), z.max(), 500.0],
                xtol=1e-12,
                ftol=1e-12,
                gtol=None,
            )
            for p in range(11)
            for start in (300.0, 1500.0)
        ]
        best = min(fits, key=lambda f: f.cost)
        worst = max(worst, abs(float(out["t1"][i, j]) / best.x[2] - 1))
    print(f"t1_ir vs scipy: {worst:.2e}")
    assert worst <= 1e-5
    assert float(out["valid"][y[-1] > 0.25 * y[-1].max()].mean()) > 0.95


def test_t2_fits_on_the_gold_standard_scan():
    optimize = pytest.importorskip("scipy.optimize")
    y = gsm("data_GSM_t2", 12)
    data, te = y.to(torch.complex64), {"te": tensor32(TE)}
    loglin = solvers.solve("t2_loglin", data, arrays=te).outputs
    # No floor: the phantom's T2 (about 2 s) is far beyond the last echo, so a floor is not determined.
    vp = solvers.solve("r2star_varpro", data, arrays=te).outputs
    worst, ratio = 0.0, []
    for i, j in foreground(y, 60):
        if not (vp["valid"][i, j] and loglin["valid"][i, j]):
            continue
        z = y[:, i, j].numpy().astype(np.float64)
        fit = optimize.least_squares(
            lambda c: z - c[0] * np.exp(-TE * c[1]),
            [z[0], 1e-3],
            x_scale=[z[0], 1e-3],
            xtol=1e-12,
            ftol=1e-12,
            gtol=None,
        )
        worst = max(worst, abs(float(vp["r2star"][i, j]) / fit.x[1] - 1))
        ratio.append(float(loglin["t2"][i, j] / vp["t2star"][i, j]))
    print(
        f"r2star_varpro vs scipy: {worst:.2e}; t2_loglin/varpro {np.median(ratio):.4f}, {len(ratio)}"
    )
    assert len(ratio) > 30 and worst <= 1e-5 and abs(np.median(ratio) - 1) < 0.02


def test_velocity_is_gan_mri_referenced_decode():
    flow = pytest.importorskip("spectramr.infrastructure.physics.signal_models.flow_encoding")
    base = m4raw_images()
    g = torch.Generator().manual_seed(0)
    phase = 3.0 * (torch.rand(4, *base.shape[-2:], generator=g) - 0.5)
    venc = torch.tensor([100.0, 120.0, 150.0])
    y = (base * torch.polar(torch.ones_like(phase), phase))[:, None]
    out = solvers.solve(
        "pc_velocity", y, arrays={"venc": venc}, scheme="four_point_reference"
    ).outputs
    ok = out["valid"] == 1
    want = torch.stack(
        [
            flow.referenced_decode_images(y[[0, d + 1], 0].movedim(0, -1), venc[d], "two_point")[
                ..., 0
            ]
            for d in range(3)
        ]
    )
    assert float((out["velocity"] - want)[:, ok].abs().max()) <= 1e-4
    assert torch.allclose(out["magnitude"][ok], y[0, 0].abs()[ok], rtol=1e-6)


def m4raw_images():
    """The coil images of a real M4Raw slice, ``(4, 256, 256)``."""
    k, _ = m4raw((8,))
    img = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k[0], dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )
    return img[0]


def test_b0_of_coil_images_is_the_planted_field():
    k, _ = m4raw((8,))
    coils = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k[0], dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )
    f = torch.linspace(-150, 150, 256).expand(256, 256)
    te = torch.tensor([4.0, 6.3])
    y = torch.stack([coils * torch.polar(torch.ones_like(f), 2e-3 * np.pi * f * t) for t in te])
    out = solvers.solve("b0_two_echo", y, arrays={"te": te}).outputs
    assert float((out["b0"] - f)[out["valid"] == 1].abs().max()) <= 2e-2
    assert float(out["alias_limit"]) == pytest.approx(500 / 2.3, rel=1e-6)


def mrf_problem(step):
    if not MRF.is_dir():
        pytest.skip("needs mrf_100mt_optimum under $SPECTRAMR_DATABASES")
    root = next(MRF.glob("1.423*/*"))
    d = np.array(np.load(root / "fingerprintDataNormed.npy", mmap_mode="r")[::step], np.complex64)
    table = np.array(np.load(root / "parameterTable.npy")[::step], np.float32)
    image = next(MRF.glob("image*/*"))
    x = np.array(np.load(image / "normalizedImageData.npy")[50], np.complex64)
    return d, table, np.moveaxis(x, -1, 0).copy()


def best_atoms(d, x):
    """``argmax_n |d_n^H x| / ||d_n||`` in complex128, ``x (V, T)``."""
    d = d.astype(np.complex128)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    return np.abs(d.conj() @ x.astype(np.complex128).T).argmax(0)


@pytest.mark.parametrize("rank", [None, 8])
def test_mrf_match_on_the_real_dictionary(rank):
    d, table, x = mrf_problem(64)
    arrays = {"dictionary": torch.from_numpy(d), "table": torch.from_numpy(table)}
    name, kw = ("mrf_match", {}) if rank is None else ("mrf_match_svd", {"rank": rank})
    out = solvers.solve(name, torch.from_numpy(x), arrays=arrays, chunk=1000, **kw).outputs
    flat = x.reshape(18, -1).T
    if rank is not None:
        u = np.linalg.svd(d.astype(np.complex128), full_matrices=False)[2][:rank]
        flat, d = flat @ u.conj().T, d.astype(np.complex128) @ u.conj().T
    want = table[best_atoms(d, flat)].T
    got = out["parameters"].numpy().reshape(table.shape[1], -1)
    ok = out["valid"].numpy().ravel() == 1
    same = (got[:, ok] == want[:, ok]).all(0).mean()
    print(f"{name}: same parameters for {same:.4f} of the voxels")
    assert ok.mean() > 0.5 and same >= 0.99


def test_a_log_linear_residual_is_under_the_weights_of_the_last_solve():
    te = 12.0 * np.arange(1, 8)
    g = np.random.default_rng(5)
    y = np.exp(-te[:, None] * g.uniform(0.01, 0.05, 40)) + 0.02 * np.abs(g.standard_normal((7, 40)))
    y = y.astype(np.float32).reshape(7, 5, 8)
    r = solvers.solve(
        "t2_loglin", torch.from_numpy(y.astype(np.complex64)), arrays={"te": tensor32(te)}
    ).outputs
    x = np.stack([np.ones(7), -te], 1)
    z = np.log(y.reshape(7, -1).astype(np.float64))
    peak = y.reshape(7, -1).astype(np.float64).max(0)
    for v in range(40):
        w = (y.reshape(7, -1)[:, v] / peak[v]) ** 2
        for _ in range(2):
            c = np.linalg.lstsq(x * np.sqrt(w)[:, None], z[:, v] * np.sqrt(w), rcond=None)[0]
            used, w = w, np.exp(2 * x @ c) / peak[v] ** 2
        want = np.sqrt((used * (z[:, v] - x @ c) ** 2).sum()) * peak[v]
        assert abs(float(r["residual"].reshape(-1)[v]) / want - 1) < 1e-6, v
