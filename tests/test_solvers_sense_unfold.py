"""``solver:sense_unfold`` against a float64 NumPy unfolding of the dense encoding of every alias set,
on planted data, on M4Raw against zero filling and ``cg_sense``, and CUDA against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, m4raw, peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def lines(h, w, r, offset=0, rows=False):
    m = torch.zeros(h, w)
    if rows:
        m[offset::r] = 1
    else:
        m[:, offset::r] = 1
    return m


def reference(y, maps, mask, r, rows):
    """``(image, g)`` from the encoding matrix of every alias set, built by applying the centred
    DFT and the mask to unit images, in float64 with the solver's ridge."""
    y, maps = (t.numpy().astype(np.complex128) for t in (y, maps))
    mask = mask.numpy()
    if rows:  # the same problem on the transposed planes
        y, maps, mask = y.swapaxes(-1, -2), maps.swapaxes(-1, -2), mask.T
    _, h, w = maps.shape
    n = w // r

    def centred(x, f):
        return np.fft.fftshift(f(np.fft.ifftshift(x), norm="ortho"))

    image, g = np.zeros((h, w), np.complex128), np.zeros((h, w))
    zero_filled = np.stack([centred(p * mask, np.fft.ifft2) for p in y])
    # projection[:, m]: what the mask makes of a unit pixel at column m.
    point = np.zeros(w)
    projection = []
    for m in range(w):
        point[:] = 0
        point[m] = 1
        projection.append(centred(centred(point, np.fft.fft) * mask[0], np.fft.ifft))
    projection = np.stack(projection, 1)
    for x in range(n):
        at = [x + m * n for m in range(r)]
        for row in range(h):
            e = maps[:, row, at] * projection[x, at][None, :]
            a = e.conj().T @ e
            if not np.abs(a).sum():
                continue
            load = 1e-6 * np.trace(a).real / r
            inv = np.linalg.inv(a + load * np.eye(r))
            image[row, at] = inv @ e.conj().T @ zero_filled[:, row, x]
            g[row, at] = np.sqrt(np.maximum((np.diag(inv) * np.diag(a)).real, 0))
    return (image.T, g.T) if rows else (image, g)


def solve(y, mask, maps, **kw):
    return solvers.solve("sense_unfold", y, mask=mask, maps=maps, **kw)


@pytest.mark.parametrize(
    ("shape", "r", "offset", "rows"),
    [((32, 24), 2, 0, False), ((45, 36), 3, 1, False), ((48, 35), 4, 3, True)],
)
def test_it_is_the_numpy_unfolding(shape, r, offset, rows):
    k, maps = synthetic(items=1, coils=5, h=shape[0], w=shape[1])
    mask = lines(*shape, r, offset, rows)
    out = solve(k[0] * mask, mask, maps[0])
    image, g = reference(k[0] * mask, maps[0], mask, r, rows)
    got, gg = out.outputs["image"].numpy(), out.outputs["gfactor"].numpy()
    errors = [np.abs(a - b).max() / np.abs(b).max() for a, b in ((got, image), (gg, g))]
    print(f"sense_unfold {shape} R={r}: image {errors[0]:.2e}, g {errors[1]:.2e}")
    assert max(errors) < 1e-4


@pytest.mark.parametrize("rows", [False, True])
def test_noiseless_data_is_recovered_and_g_is_at_least_one(rows):
    k, maps = synthetic(items=2, coils=8, h=36, w=36)
    truth = (maps.conj() * fft2c(k, inverse=True)).sum(-3) / maps.abs().square().sum(-3)
    mask = lines(36, 36, 2, 1, rows)
    out = solve(k * mask, mask, maps)
    g = out.outputs["gfactor"]
    assert rel(out.outputs["image"], truth) < 1e-3
    assert g.dtype == torch.float32 and g.min() > 0.999


def test_m4raw():
    k, maps = m4raw()
    mask = lines(256, 256, 2)
    power = maps.abs().square().sum(-3)
    # Compared where the maps carry signal: outside, the exact solve divides noise by a tiny map.
    obj = power > 0.5 * power.max()
    full = (maps.conj() * fft2c(k, inverse=True)).sum(-3)[obj] / power[obj]
    zero = (maps.conj() * fft2c(k * mask, inverse=True)).sum(-3)[obj] / power[obj]
    out = solve(k * mask, mask, maps)
    cg = solvers.solve("cg_sense", k * mask, mask=mask, maps=maps).image
    images = {"zero": 2 * zero, "unfold": out.outputs["image"][obj], "cg_sense": cg[obj]}
    errors = {n: rel(v.abs(), full.abs()) for n, v in images.items()}
    g = out.outputs["gfactor"][obj]
    print(f"M4Raw R=2 |x| on the object: {errors}; g median {g.median():.2f}, max {g.max():.2f}")
    assert errors["unfold"] < 0.5 * errors["zero"]
    assert errors["unfold"] < 1.1 * errors["cg_sense"]


def test_items_batches_and_refusals():
    k, maps = synthetic(items=2, coils=4, h=32, w=24)
    mask = lines(32, 24, 2)
    batch = torch.stack([k[0], torch.zeros_like(k[0]), k[1]]) * mask
    all_maps = torch.stack([maps[0], maps[0], maps[1]])
    whole = solve(batch, mask, all_maps)
    assert whole.status()[1] == "no_signal" and not whole.outputs["image"][1].any()
    for i in (0, 2):
        one = solve(batch[i], mask, all_maps[i])
        for name in ("image", "gfactor"):
            assert torch.equal(one.outputs[name], whole.outputs[name][i])
    with pytest.raises(ValueError, match="requires maps"):
        solvers.solve("sense_unfold", k, mask=mask)
    with pytest.raises(ValueError, match="no sample"):
        solve(k, torch.zeros(32, 24), maps)
    empty = all_maps.clone()
    empty[0] = 0
    r = solve(batch, mask, empty)
    assert r.status()[0] == "no_signal" and not r.outputs["image"][0].any()
    acs = mask.clone()
    acs[:, 10:14] = 1
    with pytest.raises(ValueError, match="every R-th"):
        solve(k, acs, maps)
    broken = maps.clone()
    broken[0, 0, 3, 5] = float("nan")
    with pytest.raises(ValueError, match="maps holds a NaN"):
        solve(k, mask, broken)
    random = (torch.rand(32, 24) < 0.5).float()
    with pytest.raises(ValueError, match="not whole lines"):
        solve(k, random, maps)
    with pytest.raises(ValueError, match="R <= coils"):
        solve(k, lines(32, 24, 6), maps)


@CUDA
def test_cuda_agrees_with_the_host():
    k, maps = synthetic(items=3, coils=5, h=45, w=36)
    mask = lines(45, 36, 3, 1)
    host = solve(k * mask, mask, maps)
    dev = solve((k * mask).cuda(), mask.cuda(), maps.cuda())
    for name in ("image", "gfactor"):
        err = peak(dev.outputs[name].cpu(), host.outputs[name])
        print(f"sense_unfold {name}: cuda against host {err:.2e}")
        assert err < 1e-5
    broken = maps.clone()
    broken[1, 0, 3, 5] = float("nan")
    with pytest.raises(ValueError, match="maps holds a NaN"):
        solve((k * mask).cuda(), mask.cuda(), broken.cuda())
