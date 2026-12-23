"""``blip`` of ``spectramr_io.solvers`` against a float64 NumPy iteration, its own certificate, noise,
the real 0.1 T MRF image stack, and ``subspace_cg`` followed by matching on a long fingerprint;
CUDA against the host for ``solver:blip`` (``precision_table.rs``)."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

MRF = Path(DB) / "external/mrf_100mt_optimum/extracted"
T1 = np.geomspace(100, 2500, 24)
T = 40
CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def fft2(x, inverse=False):
    f = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(f(np.fft.ifftshift(x, (-2, -1)), norm="ortho"), (-2, -1))


def dictionary(t=T):
    time = 30.0 + 60.0 * np.arange(t)
    d = (1 - 2 * np.exp(-time / T1[:, None])) * np.exp(0.13j * np.arange(t))
    return d.astype(np.complex64), T1[:, None].astype(np.float32)


def problem(keep=0.5, noise=0.0, coils=3, h=24, w=28, seed=0, t=T, scale=1.0, atoms=None):
    """``kspace (T, C, H, W)``, mask ``(T, H, W)``, maps ``(C, H, W)``, truth atom and object."""
    g = np.random.default_rng(seed)
    d = dictionary(t)[0] if atoms is None else atoms
    y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
    angle = 2 * np.pi * np.arange(coils) / coils
    maps = np.exp(
        -((y - np.sin(angle)[:, None, None]) ** 2 + (x - np.cos(angle)[:, None, None]) ** 2) / 2
    )
    maps = maps * np.exp(1j * (angle[:, None, None] * x + y))
    maps /= np.sqrt((np.abs(maps) ** 2).sum(0))
    inside = y**2 + x**2 < 0.5
    atom = ((x > 0) * 7 + (y > 0) * 11 + 3).astype(int)
    series = (d[atom] * (inside * (2 + 1j))[..., None]).transpose(2, 0, 1)
    mask = (g.random((t, h, w)) < keep).astype(np.float32)
    k = fft2(maps[None] * series[:, None])
    k = k + noise * (g.standard_normal(k.shape) + 1j * g.standard_normal(k.shape)) / np.sqrt(2)
    k = (k * mask[:, None] * scale).astype(np.complex64)
    return k, mask, maps.astype(np.complex64), atom, inside


def solve(k, mask, maps, d=None, device="cpu", **kw):
    d, table = dictionary(k.shape[-4]) if d is None else d
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
    return solvers.solve(
        "blip",
        to(k),
        mask=to(mask),
        maps=to(maps),
        arrays={"dictionary": to(d), "table": to(table)},
        **kw,
    )


class Reference:
    """The same iteration in complex128, written from Davies et al."""

    def __init__(self, k, mask, maps, d):
        self.mask, self.maps = mask.astype(np.float64)[:, None], maps.astype(np.complex128)
        self.d = d.astype(np.complex128)
        self.unit = self.d / np.linalg.norm(self.d, axis=1, keepdims=True)
        self.y = self.mask * k.astype(np.complex128)

    def forward(self, x):
        return self.mask * fft2(self.maps[None] * x[:, None])

    def adjoint(self, r):
        return (self.maps.conj()[None] * fft2(self.mask * r, True)).sum(1)

    def project(self, z):
        flat = z.reshape(len(z), -1)
        c = self.unit.conj() @ flat
        best = np.abs(c).argmax(0)
        return (self.unit[best].T * c[best, np.arange(flat.shape[1])]).reshape(z.shape), best

    def step(self, x, mu):
        return self.project(x + mu * self.adjoint(self.y - self.forward(x)))[0]

    def run(self, iterations):
        low = 1 / (np.abs(self.maps) ** 2).sum(0).max()
        top = max(low * self.y.size / (self.mask.sum() * self.y.shape[1]), low)
        mu = top
        x = np.zeros_like(self.adjoint(self.y))
        new = self.step(x, mu)
        for _ in range(iterations):
            d = new - x
            rejected = (
                mu > low * (1 + 1e-6)
                and mu * np.linalg.norm(self.forward(d)) ** 2 > np.linalg.norm(d) ** 2
            )
            if rejected:
                mu = max(mu / 2, low)
            else:
                x, mu = new, top
            new = self.step(x, mu)
        return x, mu, np.linalg.norm(new - x) / np.linalg.norm(new)


@pytest.mark.parametrize("keep", [1.0, 0.5, 0.2])
def test_blip_is_the_reference_iteration(keep):
    k, mask, maps, _, _ = problem(keep, noise=0.02)
    out = solve(k, mask, maps, tol=0, max_iter=15)
    ref = Reference(k, mask, maps, dictionary()[0])
    x, mu, residual = ref.run(15)
    got = out.image.numpy()
    assert np.linalg.norm(got - x) <= 1e-4 * np.linalg.norm(x)
    assert float(out.info["step"]) == pytest.approx(mu, rel=1e-5)
    assert float(out.info["residual"]) == pytest.approx(residual, rel=1e-2, abs=1e-6)
    _, best = ref.project(x)
    valid = out.outputs["valid"].numpy().ravel() == 1
    assert (
        out.outputs["parameters"].numpy().ravel()[valid] == T1.astype(np.float32)[best[valid]]
    ).all()
    r = ref.forward(x) - ref.y
    assert float(out.info["data_residual"]) == pytest.approx(
        np.linalg.norm(r) / np.linalg.norm(ref.y), rel=1e-3
    )


def test_blip_recovers_planted_parameters_and_its_certificate_holds():
    k, mask, maps, atom, inside = problem(0.5)
    out = solve(k, mask, maps)
    assert out.status() == ["converged"]
    valid = out.outputs["valid"].numpy() == 1
    assert valid[inside].all() and not valid[~inside].any()
    assert (
        out.outputs["parameters"].numpy()[0][inside] == T1.astype(np.float32)[atom[inside]]
    ).all()
    assert np.abs(out.outputs["m0"].numpy()[inside] - (2 + 1j)).max() < 1e-2
    # The fixed point, recomputed outside.
    ref = Reference(k, mask, maps, dictionary()[0])
    x = out.image.numpy().astype(np.complex128)
    moved = ref.step(x, float(out.info["step"])) - x
    assert np.linalg.norm(moved) <= 1.3e-4 * np.linalg.norm(x)


def test_one_iteration_is_not_called_converged():
    k, mask, maps, _, _ = problem(0.2)
    out = solve(k, mask, maps, max_iter=1, check_every=1)
    assert float(out.info["status"]) == 0 and float(out.info["residual"]) > 1e-4


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_validity_holds_at_any_scale(scale):
    k, mask, maps, atom, inside = problem(0.5, noise=0.05, scale=scale)
    out = solve(k, mask, maps)
    valid = out.outputs["valid"].numpy() == 1
    assert valid[inside].mean() > 0.95 and valid[~inside].mean() < 0.05
    got = out.outputs["parameters"].numpy()[0][valid & inside]
    assert np.median(np.abs(got / T1[atom[valid & inside]] - 1)) < 0.1


@pytest.mark.parametrize("keep", [1.0, 0.5, 0.2])
@pytest.mark.parametrize("coils", [1, 4])
def test_noise_alone_is_not_valid(keep, coils):
    k, mask, maps, _, _ = problem(keep, noise=1.0, coils=coils, seed=3)
    # The same draw without noise, subtracted: noise alone under the same mask.
    out = solve(k - problem(keep, coils=coils, seed=3)[0], mask, maps)
    assert out.outputs["valid"].mean() <= 0.005
    assert out.outputs["parameters"].isnan().float().mean() >= 0.995


def test_blip_item_is_solved_alone_or_in_a_batch_alike():
    a, b = problem(0.5, noise=0.05), problem(0.5, noise=0.3, seed=1)
    k, mask = np.stack([a[0], b[0]]), np.stack([a[1], b[1]])
    both = solve(k, mask, a[2])
    one = solve(b[0], b[1], a[2])
    for key, v in one.outputs.items():
        assert torch.equal(both.outputs[key][1].nan_to_num(), v.nan_to_num()), key


def test_an_item_of_zeros_has_no_signal():
    k, mask, maps, _, _ = problem(0.5)
    out = solve(np.stack([np.zeros_like(k), k]), mask, maps)
    assert out.status() == ["no_signal", "converged"]
    assert not out.image[0].any() and not out.outputs["valid"][0].any()


def test_blip_refusals():
    k, mask, maps, _, _ = problem()
    d, table = dictionary()
    zero = d.copy()
    zero[5] = 0
    with pytest.raises(ValueError, match="atom.*zero"):
        solve(k, mask, maps, d=(zero, table))
    with pytest.raises(ValueError, match="blip: needs k-space"):
        solve(k, mask, maps, d=(d[:, :-1], table))
    with pytest.raises(ValueError, match="blip: needs k-space"):
        solve(k, mask, maps, d=(d, table[:-1]))
    with pytest.raises(ValueError, match="blip: needs k-space"):
        solve(k, mask, maps, significance=2.0)
    with pytest.raises(ValueError, match="significance"):
        solve(k, mask, maps, significance=0.0)
    with pytest.raises(ValueError, match="requires the array"):
        solvers.solve(
            "blip", torch.from_numpy(k), mask=torch.from_numpy(mask), maps=torch.from_numpy(maps)
        )


def test_blip_on_the_real_dictionary_and_images():
    """In vivo 0.1 T images (18 points), retrospectively undersampled: BLIP's T1 is closer to the
    fully sampled match than the zero-filled match's."""
    if not MRF.is_dir():
        pytest.skip("needs mrf_100mt_optimum under $SPECTRAMR_DATABASES")
    root = next(MRF.glob("1.423*/*"))
    d = np.array(np.load(root / "fingerprintDataNormed.npy", mmap_mode="r")[::64], np.complex64)
    table = np.array(np.load(root / "parameterTable.npy")[::64], np.float32)
    image = next(MRF.glob("image*/*"))
    x = np.moveaxis(np.array(np.load(image / "normalizedImageData.npy")[50], np.complex64), -1, 0)
    h, w = x.shape[1:]
    g = np.random.default_rng(0)
    mask = (g.random((18, h, w)) < 0.7).astype(np.float32)
    one = np.ones((1, h, w), np.complex64)
    k = (fft2(x[:, None]) * mask[:, None]).astype(np.complex64)
    arrays = {"dictionary": torch.from_numpy(d), "table": torch.from_numpy(table)}
    full = solvers.solve("mrf_match", torch.from_numpy(x.copy()), arrays=arrays).outputs
    filled = fft2(mask[:, None] * k, True)[:, 0].astype(np.complex64)
    zf = solvers.solve("mrf_match", torch.from_numpy(filled.copy()), arrays=arrays).outputs
    out = solve(k, mask, one, d=(d, table))
    # The stack is normalised per voxel and mostly noise, so `valid` rejects many of its voxels:
    # the series itself is matched, as the zero-filled one is.
    found = solvers.solve("mrf_match", out.image, arrays=arrays).outputs
    obj = np.abs(x[0]) > 0.2 * np.abs(x[0]).max()
    want = full["parameters"].numpy()[0]
    error = lambda got: np.median(np.abs(got[obj] / want[obj] - 1))  # noqa: E731
    got = found["parameters"].numpy()[0]
    print(
        "median T1 difference: blip", error(got), "zero filled", error(zf["parameters"].numpy()[0])
    )
    assert error(got) < error(zf["parameters"].numpy()[0])


def test_subspace_cg_then_matching_on_a_long_fingerprint():
    """M3: ``subspace_cg`` in the dictionary's basis, then ``mrf_match``, over 200 frames."""
    t = 200
    k, mask, maps, atom, inside = problem(0.3, t=t)
    d, table = dictionary(t)
    basis = np.linalg.svd(d.astype(np.complex128).T, full_matrices=False)[0][:, :6].astype(
        np.complex64
    )
    out = solvers.solve(
        "subspace_cg",
        torch.from_numpy(k),
        mask=torch.from_numpy(mask),
        maps=torch.from_numpy(maps),
        arrays={"basis": torch.from_numpy(basis)},
    )
    found = solvers.solve(
        "mrf_match",
        out.image,
        arrays={"dictionary": torch.from_numpy(d), "table": torch.from_numpy(table)},
    ).outputs
    got = found["parameters"].numpy()[0][inside]
    assert np.median(np.abs(got / T1[atom[inside]] - 1)) < 0.05


def parity_problem(coils):
    """Two items on atoms of random phases.

    The test dictionary's neighbouring atoms correlate with a noisy voxel within 5e-9 of each
    other: float32 rounding picks the atom, that one voxel decides a step's acceptance, and the
    whole item then takes another path (7 % of its image), on either device or a host run of data
    moved by 6e-8.
    """
    d, table = dictionary()
    d = np.exp(2j * np.pi * np.random.default_rng(7).random(d.shape)).astype(np.complex64)
    a = problem(0.5, noise=0.05, coils=coils, atoms=d)
    b = problem(0.3, noise=0.2, coils=coils, seed=1, atoms=d)
    return np.stack([a[0], b[0]]), np.stack([a[1], b[1]]), a[2], (d, table)


@pytest.mark.parametrize("coils", [1, 3])
def test_the_parity_problem_of_blip_is_stable_under_rounding(coils):
    """What the device comparison needs: no decision within float32 rounding."""
    k, mask, maps, d = parity_problem(coils)
    want = solve(k, mask, maps, d=d, tol=0, max_iter=20).outputs["image"].numpy()
    g = np.random.default_rng(1)
    for scale in (6e-8, 3e-7, 1e-6):
        moved = (k * (1 + scale * g.standard_normal(k.shape))).astype(np.complex64)
        got = solve(moved, mask, maps, d=d, tol=0, max_iter=20).outputs["image"].numpy()
        assert (np.abs(got - want) <= 1e-4 * np.abs(want) + 1e-6).all()


@CUDA
@pytest.mark.parametrize("coils", [1, 3])
def test_blip_on_cuda_is_the_host(coils):
    k, mask, maps, d = parity_problem(coils)
    host = solve(k, mask, maps, d=d, tol=0, max_iter=20)
    dev = solve(k, mask, maps, d=d, tol=0, max_iter=20, device="cuda")
    for key, want in host.outputs.items():
        got = dev.outputs[key].cpu()
        assert torch.equal(got.isnan(), want.isnan()), key
        want, got = want.nan_to_num(), got.nan_to_num()
        assert bool(((got - want).abs() <= 1e-4 * want.abs() + 1e-6).all()), key
    for key in ("status", "iterations", "residual", "step", "data_residual"):
        assert torch.allclose(dev.info[key].cpu(), host.info[key], rtol=1e-3), key


@CUDA
def test_subspace_cg_on_cuda_is_the_host_past_64_frames():
    k, mask, maps, _, _ = problem(0.3, t=100)
    d, _ = dictionary(100)
    basis = np.linalg.svd(d.astype(np.complex128).T, full_matrices=False)[0][:, :5].astype(
        np.complex64
    )
    call = lambda device: solvers.solve(  # noqa: E731
        "subspace_cg",
        torch.from_numpy(k).to(device),
        mask=torch.from_numpy(mask).to(device),
        maps=torch.from_numpy(maps).to(device),
        arrays={"basis": torch.from_numpy(basis).to(device)},
        tol=0,
        max_iter=10,
    )
    host, dev = call("cpu").image, call("cuda").image.cpu()
    assert (dev - host).abs().max() <= 1e-4 * host.abs().max()


def test_blip_items_of_a_batch_stand_alone_past_a_pixel_run():
    """1300 pixels per item: no multiple of the 1024 one task takes."""
    a = problem(0.5, noise=0.05, h=26, w=50)
    b = problem(0.4, noise=0.2, h=26, w=50, seed=1)
    k, mask = np.stack([a[0], b[0]]), np.stack([a[1], b[1]])
    both = solve(k, mask, a[2], tol=0, max_iter=3).outputs
    for item in (0, 1):
        alone = solve(k[item], mask[item], a[2], tol=0, max_iter=3).outputs
        for key, want in alone.items():
            torch.testing.assert_close(both[key][item], want, rtol=0, atol=0, equal_nan=True)
