"""``unwrap_quality`` and ``unwrap_quality_3d`` of ``spectramr_io.solvers`` against sequential region
growing from a seed (float64 NumPy, a heap), scikit-image and planted phases; CUDA against the host
(``solver:unwrap_quality`` of ``precision_table.rs``)."""

import heapq
from itertools import product

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import m4raw
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
TAU = 2 * np.pi
SHAPES = [("unwrap_quality", (1, 41, 53)), ("unwrap_quality_3d", (9, 24, 31))]
RULES = ("second_difference", "magnitude")


def solve(name, z, device="cpu", mask=None, **kw):
    """The outputs of the volume ``z``, ``(d, h, w)``, which the 2-D method reads as one plane."""
    x = torch.from_numpy(np.ascontiguousarray(z, np.complex64)).to(device)
    if mask is not None:
        kw["mask"] = torch.from_numpy(mask.astype(np.float32)).to(device)
    out = solvers.solve(name, x, **kw).outputs
    out = {k: v.cpu().numpy().reshape(z.shape if k == "phase" else -1) for k, v in out.items()}
    counts = ("residues", "regions", "breaks")
    assert all((out[k] == out[k][0]).all() for k in counts)
    return out | {k: int(out[k][0]) for k in counts}


def problem(shape, noise=0.35, seed=0):
    """A phase of several turns, its noisy phasors of uneven size, and the phase of those."""
    g = np.random.default_rng(seed)
    d, y, x = (np.linspace(-1, 1, n) if n > 1 else np.zeros(1) for n in shape)
    d, y, x = np.meshgrid(d, y, x, indexing="ij")
    phi = 11 * np.exp(-2 * (x**2 + y**2 + 0.4 * d**2)) + 5 * x - 3 * y * x + 2 * d
    z = (1.2 + x * y) * np.exp(1j * phi)
    z = z + noise * (g.standard_normal(shape) + 1j * g.standard_normal(shape))
    return phi, z.astype(np.complex64)


def torn(theta, inside):
    """The pairs of neighbours in the region more than half a turn apart."""
    count = 0
    for a in range(3):
        both = np.logical_and(*(np.take(inside, i, a) for i in ends(inside.shape[a])))
        count += (both & (np.abs(np.diff(theta.astype(float), axis=a)) > np.pi + 1e-5)).sum()
    return count


def ends(n):
    return np.arange(n - 1), np.arange(1, n)


def wrap(x):
    return x - TAU * np.round(x / TAU)


def reliability(z, inside, rule):
    if rule == "magnitude":
        return np.where(inside, np.abs(z.astype(complex)), 0)
    size, phi = z.shape, np.angle(z.astype(complex))
    total, lines = np.zeros(size), np.zeros(size)
    for step in product((-1, 0, 1), repeat=3):
        if step <= (0, 0, 0):
            continue
        for v in np.argwhere(inside):
            a, b = tuple(v - step), tuple(v + step)
            within = all(0 <= p < n for q in (a, b) for p, n in zip(q, size, strict=True))
            if within and inside[a] and inside[b]:
                v = tuple(v)
                total[v] += (wrap(phi[b] - phi[v]) - wrap(phi[v] - phi[a])) ** 2
                lines[v] += 1
    some = np.maximum(lines, 1)
    return np.where(inside, np.where(lines > 0, 1 / np.sqrt(total / some + 1e-300), 1 / TAU), 0)


def grown(z, inside, rule, seed=0):
    """Region growing: from a random voxel, always across the strongest pair of the rim. Equal
    pairs, which voxels without a second difference make, go in the library's order."""
    trust, phi = reliability(z, inside, rule), np.angle(z.astype(complex))
    out, left = np.zeros(z.shape), inside.copy()
    order = np.random.default_rng(seed).permutation(np.argwhere(inside))
    axes = [(a, s * np.eye(3, dtype=int)[2 - a]) for a in range(3) for s in (1, -1)]
    number = np.arange(z.size).reshape(z.shape)
    for start in map(tuple, order):
        if not left[start]:
            continue
        region: list[tuple] = []
        rim: list[tuple] = [(0.0, 0, start, phi[start])]
        while rim:
            *_, v, at = heapq.heappop(rim)
            if not left[v]:
                continue
            left[v], out[v] = False, at
            region.append(v)
            for a, step in axes:
                u = tuple(np.add(v, step))
                if all(0 <= p < n for p, n in zip(u, z.shape, strict=True)) and left[u]:
                    ahead = at + wrap(phi[u] - phi[v])
                    pair = (3 * min(int(number[u]), int(number[v])) + a) * 0x9E3779B1 % 2**32
                    heapq.heappush(rim, (-np.float32(trust[v] + trust[u]), -pair, u, ahead))
        where = tuple(np.transpose(region))
        out[where] -= TAU * np.round(out[where].mean() / TAU)
    return out


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(("name", "shape"), SHAPES)
def test_equals_region_growing_from_any_seed(name, shape, rule):
    _, z = problem(shape)
    inside = np.ones(shape, bool)
    inside[..., 20:22] = False
    out = solve(name, np.where(inside, z, 0), reliability=rule)
    for seed in (0, 1):
        want = grown(z, inside, rule, seed)
        assert np.abs(out["phase"] - want).max() <= 2e-6
    assert out["regions"] == 2
    assert out["residues"] > 0  # The noise makes the path matter.
    assert out["breaks"] == torn(want, inside) > 0


@pytest.mark.parametrize(("name", "shape"), SHAPES)
def test_recovers_the_phase_and_sees_a_wrong_sign(name, shape):
    phi, z = problem(shape, noise=0.0)
    out = solve(name, z)
    off = out["phase"] - phi
    assert np.ptp(off) <= 2e-6
    assert (out["residues"], out["regions"], out["breaks"]) == (0, 1, 0)
    assert np.ptp(solve(name, z.conj())["phase"] - phi) > 10


def ring(shape):
    """A phase that turns once around a hole of the mask: no unwrapping of it is smooth."""
    d, h, w = shape
    y, x = np.mgrid[:h, :w] - np.array([h - 1, w - 1])[:, None, None] / 2
    inside = np.repeat((np.hypot(x, y) > 4)[None], d, 0)
    return np.repeat(np.exp(1j * np.arctan2(y, x))[None], d, 0), inside


@pytest.mark.parametrize(("name", "shape"), SHAPES)
def test_a_loop_around_a_hole_is_counted_though_no_face_is(name, shape):
    z, inside = ring(shape)
    out = solve(name, z, mask=inside[0])
    assert (out["residues"], out["regions"]) == (0, 1)
    assert out["breaks"] == torn(out["phase"], inside) >= shape[0] * 5


def test_the_volume_joins_what_a_plane_cannot():
    """A wall splits every plane but the last: only the path through that one knows the turns."""
    phi, z = problem((9, 24, 31), noise=0.0)
    inside = np.ones(z.shape, bool)
    inside[:-1, :, 15] = False
    out = solve("unwrap_quality_3d", np.where(inside, z, 0))
    assert out["regions"] == 1
    assert np.ptp((out["phase"] - phi)[inside]) <= 2e-6
    planes = [solve("unwrap_quality", np.where(inside, z, 0)[k : k + 1]) for k in range(9)]
    assert [p["regions"] for p in planes] == [2] * 8 + [1]


@pytest.mark.parametrize(("name", "shape"), SHAPES)
def test_agrees_with_scikit_image(name, shape):
    restoration = pytest.importorskip("skimage.restoration")
    _, z = problem(shape, noise=0.1)
    want = restoration.unwrap_phase(np.angle(z).squeeze()).reshape(shape)
    off = solve(name, z)["phase"] - want
    assert np.abs(off - np.median(off)).max() <= 1e-5


def m4raw_coil():
    k, _ = m4raw((8,))
    axes = (-2, -1)
    x = np.fft.ifftshift(k[0, 0].numpy().astype(complex), axes=axes)
    z = np.fft.fftshift(np.fft.ifft2(x, norm="ortho"), axes=axes)
    return (z / np.abs(z).max()).astype(np.complex64)[None]


@pytest.mark.parametrize("rule", RULES)
def test_m4raw_coil_phase_equals_region_growing(rule):
    """The phase of a coil image, times a planted field of several turns."""
    z = m4raw_coil()
    y, x = np.mgrid[:256, :256] / 128 - 1
    z = (z * np.exp(1j * (9 * x * y + 7 * x)))[:, 40:216, 40:216].astype(np.complex64)
    inside = np.abs(z) > 0.1
    out = solve("unwrap_quality", z, mask=inside[0], reliability=rule)
    want = grown(z, inside, rule)
    assert np.abs(out["phase"] - want).max() <= 2e-6
    assert np.ptp(out["phase"][inside]) > TAU


def test_bad_input_is_refused_by_name():
    _, z = problem((1, 16, 16))
    with pytest.raises(ValueError, match="unwrap_quality.*reliability"):
        solve("unwrap_quality", z, reliability="gradient")
    with pytest.raises(ValueError, match="unwrap_quality_3d.*slice"):
        solve("unwrap_quality_3d", z[0])
    with pytest.raises(TypeError, match="unwrap_quality: .*complex64"):
        solvers.solve("unwrap_quality", torch.ones((1, 16, 16)))


@CUDA
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(("name", "shape"), [*SHAPES, ("unwrap_quality", (1, 320, 320))])
def test_cuda_agrees_with_the_host(name, shape, rule):
    """The same turns everywhere, so what is left is the arctangent."""
    _, z = problem(shape)
    z[..., 20:22] = 0
    host, device = (solve(name, z, d, reliability=rule) for d in ("cpu", "cuda"))
    assert np.abs(host["phase"] - device["phase"]).max() <= 2e-7 * np.abs(host["phase"]).max()
    assert host["regions"] == device["regions"]
    assert host["residues"] == device["residues"]
    assert host["breaks"] == device["breaks"] > 0
