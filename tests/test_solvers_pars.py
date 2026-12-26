"""``solver:pars`` against weights computed in float64 NumPy from the dense encoding of every
missing sample's neighbours, on M4Raw against zero filling, and CUDA against the host."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _kspace_problems import CUDA, error, noisy, wide
from _solver_problems import columns, m4raw, peak, rel, rss
from spectramr_io import solvers

LAM = 0.01


def reference(y, mask, maps, radius, sign=-1):
    """``w = e E^H (E E^H + lam ||E E^H||_F / n)^-1``: row ``j`` of ``E`` is the coil map of sample
    ``j`` times ``exp(sign 2 pi i k_j r / N)`` over the pixels ``r``."""
    y, maps, mask = wide(y), wide(maps), mask.numpy() != 0
    coils, h, w = y.shape
    r0, r1 = np.meshgrid(np.arange(h) - h // 2, np.arange(w) - w // 2, indexing="ij")

    def encode(i, j):
        turn = (i - h // 2) * r0 / h + (j - w // 2) * r1 / w
        return (maps * np.exp(sign * 2j * np.pi * turn)).reshape(coils, -1)

    out, weights = np.where(mask, y, 0), {}
    for i, j in np.argwhere(~mask):
        near = [
            (a, b)
            for a in range(h)
            for b in range(w)
            if mask[a, b] and (a - i) ** 2 + (b - j) ** 2 <= radius**2
        ]
        if not near:
            continue
        # The weights depend on the offsets alone; the encoding is taken about the sample itself.
        key = tuple((a - i, b - j) for a, b in near)
        if key not in weights:
            e = np.concatenate([encode(a, b) for a, b in near])
            m = e @ e.conj().T
            m = m + LAM * np.linalg.norm(m) / len(m) * np.eye(len(m))
            weights[key] = np.linalg.solve(m.T, (encode(i, j) @ e.conj().T).T).T
        out[:, i, j] = weights[key] @ np.concatenate([y[:, a, b] for a, b in near])
    return out


def scattered(h, w):
    g = np.random.default_rng(3)
    m = (g.random((h, w)) < 0.5).astype(np.float32)
    m[h // 2 - 2 : h // 2 + 2, w // 2 - 2 : w // 2 + 2] = 1
    return torch.from_numpy(m)


@pytest.mark.parametrize("kind", ["columns", "rows", "points"])
def test_it_is_the_numpy_solution(kind):
    k, maps = noisy(coils=3, h=16, w=18)
    mask = {
        "columns": columns(18, 3, 0, 16),
        "rows": columns(16, 2, 0, 18).T.contiguous(),
        "points": scattered(16, 18),
    }[kind]
    r = solvers.solve("pars", k * mask, mask=mask, maps=maps, kspace_radius=3.0, lam=LAM)
    got = r.outputs["kspace"][0].numpy()
    want = reference(k[0], mask, maps[0], 3.0)
    err = error(got, want)
    print(f"pars {kind}: {err:.2e} against numpy")
    assert err < 1e-5
    assert np.array_equal(got[:, mask.numpy() != 0], k[0].numpy()[:, mask.numpy() != 0])
    # The other sign of the transform is another method.
    assert error(got, reference(k[0], mask, maps[0], 3.0, sign=1)) > 0.01


def test_m4raw():
    k, maps = m4raw()
    mask = columns(256, 2, 0, 256)
    full, zero = rss(k), rel(rss(k * mask), rss(k))
    r = solvers.solve("pars", k * mask, mask=mask, maps=maps)
    got = rel(rss(r.outputs["kspace"]), full)
    print(f"pars M4Raw R=2 without calibration lines: RSS error {got:.4f}, zero filled {zero:.4f}")
    assert r.status() == ["converged"] and got < 0.6 * zero


def test_items_masks_and_refusals():
    k, maps = noisy(items=2, h=24, w=24)
    masks = torch.stack([columns(24, 2, 0), columns(24, 3, 0)])
    whole = solvers.solve("pars", k * masks[:, None], mask=masks, maps=maps).outputs["kspace"]
    shared = solvers.solve("pars", k * masks[:, None], mask=masks, maps=maps[:1])
    for i in range(2):
        one = solvers.solve("pars", k[i] * masks[i], mask=masks[i], maps=maps[i], threads=1)
        assert torch.equal(one.outputs["kspace"], whole[i])
        assert torch.equal(one.outputs["kspace"], shared.outputs["kspace"][i])
    with pytest.raises(ValueError, match="requires maps"):
        solvers.solve("pars", k, mask=masks)
    with pytest.raises(ValueError, match="kspace_radius must be at least 1"):
        solvers.solve("pars", k, mask=masks, maps=maps, kspace_radius=0.5)
    with pytest.raises(ValueError, match="fit the 24 x 24"):
        solvers.solve("pars", k, mask=masks, maps=maps, kspace_radius=12.0)
    with pytest.raises(ValueError, match="reduction_over_coils"):
        solvers.solve("pars", k, mask=columns(24, 6, 0), maps=maps)
    quality = solvers.check("pars", k, mask=columns(24, 4, 0), maps=maps, kspace_radius=1.0)
    # Columns 2, 6, ..., 22 lie two from a sampled one, column 23 three.
    assert quality["quality"]["holes_without_sources"]["value"] == 24 * 7


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
def test_cuda_agrees_with_the_host():
    k, maps = noisy(items=2, coils=5, h=40, w=36)
    for name, mask in {"lines": columns(36, 3, 0, 40), "points": scattered(40, 36)}.items():
        host = solvers.solve("pars", k * mask, mask=mask, maps=maps).outputs["kspace"]
        dev = solvers.solve("pars", (k * mask).cuda(), mask=mask.cuda(), maps=maps.cuda())
        err = peak(dev.outputs["kspace"].cpu(), host)
        print(f"pars {name}: cuda against host {err:.2e}")
        assert err < 1e-4
