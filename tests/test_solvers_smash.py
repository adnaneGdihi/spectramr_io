"""``solver:smash``: the four calibrations against float64 NumPy fits and a dense least squares, an
array of exact harmonics recovered to rounding, M4Raw, and CUDA against the host."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _kspace_problems import CUDA, error, ifft2c, noisy, ridge, wide
from _solver_problems import columns, fft2c, m4raw, peak, rel
from spectramr_io import solvers

LAM = 0.01


def nearest(kept, line):
    return min(kept, key=lambda k: (abs(k - line), k))


def composed(y, weights):
    """The composite ``sum_c n_c y_c``, by default with each coil's k-space centre turned real."""
    h, w = y.shape[1:]
    if weights is None:
        centre = y[:, h // 2, w // 2]
        weights = centre.conj() / np.abs(centre)
    return np.tensordot(weights, y, 1)


def reference(y, line, how, maps=None, weights=None, sign=-1):
    """The composite image from line-by-line combinations; ``line`` says which columns of the coil
    k-space ``(C, H, W)`` are sampled."""
    coils, h, w = y.shape
    sampled = np.flatnonzero(line)
    y = np.where(line, y, 0)
    kept = [at for at in sampled if at % 3 == 0] if how == "auto" else list(sampled)
    out = np.zeros((h, w), np.complex128)
    made = composed(y, weights)
    r = np.arange(w) - w // 2
    for at in range(w):
        k = nearest(kept, at)
        m = at - k
        if how == "maps":
            assert maps is not None
            a = maps.reshape(coils, -1).T
            n = ridge(a, np.tile(np.exp(sign * 2j * np.pi * m * r / w), h), LAM)[:, 0]
        elif m == 0:
            out[:, at] = made[:, at]
            continue
        else:
            pairs = [p for p in kept if p + m in sampled]
            if how == "auto":
                pairs = [nearest(pairs, w // 2)]
            a = np.concatenate([y[:, :, p].T for p in pairs])
            n = ridge(a, np.concatenate([made[:, p + m] for p in pairs]), LAM)[:, 0]
        out[:, at] = n @ y[:, :, k]
    return ifft2c(out)


def solve(k, mask, how, maps=None, **kw):
    return solvers.solve("smash", k * mask, mask=mask, maps=maps, calibration=how, **kw)


@pytest.mark.parametrize("how", ["maps", "auto", "vd_auto"])
@pytest.mark.parametrize("rows", [False, True])
def test_it_is_the_numpy_fit(how, rows):
    k, maps = noisy(coils=5, h=20, w=24, noise=0.02)
    mask = columns(24, 3, 7, 20)
    given, kw = (maps, {}) if how == "maps" else (None, {"lam": LAM})
    want = reference(wide(k[0]), mask[0].numpy() != 0, how, wide(maps[0]))
    if rows:
        k, mask = k.mT.contiguous(), mask.T.contiguous()
        given = given if given is None else given.mT.contiguous()
    got = solve(k, mask, how, given, **kw).image[0].numpy()
    got = got.T if rows else got
    err = error(got, want)
    print(f"smash {how} rows={rows}: {err:.2e} against numpy")
    assert err < 1e-5
    if how == "maps":
        plain = wide(k[0].mT if rows else k[0])
        other = reference(plain, columns(24, 3, 7)[0].numpy() != 0, how, wide(maps[0]), sign=1)
        assert error(got, other) > 0.05, "the harmonics of the other sign"


def test_a_given_composite_is_the_one_reconstructed():
    k, _ = noisy(items=2, coils=4, h=20, w=24)
    mask = columns(24, 3, 7, 20)
    n = torch.tensor([[1, 1j, 0.5, -1], [0.3, 1, 1, 2j]])
    r = solve(k, mask, "vd_auto", arrays={"composite": n}, lam=LAM)
    for i in range(2):
        want = reference(wide(k[i]), mask[0].numpy() != 0, "vd_auto", weights=wide(n[i]))
        assert error(r.image[i].numpy(), want) < 1e-5
    full = solve(k, torch.ones(20, 24), "vd_auto", arrays={"composite": n})
    assert peak(full.image, fft2c((n[..., None, None] * k).sum(1), inverse=True)) < 1e-6


def harmonics(coils, h, w):
    """An array whose coils are the harmonics themselves, which SMASH needs no more than."""
    turn = 2 * np.pi * (torch.arange(w) - w // 2) / w
    order = torch.arange(coils) - coils // 2
    maps = torch.polar(torch.ones(coils, w), order[:, None] * turn)
    return maps[:, None].expand(1, coils, h, w).contiguous()


def test_exact_harmonics_recover_the_object_and_not_beyond_their_number():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 1, 16, 24, dtype=torch.complex64, generator=g)
    maps = harmonics(3, 16, 24)
    k = fft2c(maps * x)
    # Interleaved so that every missing line lies between two sampled ones.
    three, four = columns(24, 3, 0, 16, 1), columns(24, 4, 0, 16, 1)
    r = solve(k, three, "maps", maps, lam=1e-10)
    err = rel(r.image, x[:, 0])
    print(f"smash with exact harmonics, R = coils = 3: {err:.2e}")
    assert err < 1e-5
    with pytest.raises(ValueError, match="reduction_over_coils"):
        solve(k, four, "maps", maps)


def dense(y, mask, maps, order, mu):
    """Generalized SMASH row by row: ``min ||M F S x - y||^2 + mu ||x||^2``, ``S`` the maps cut to
    ``order`` harmonics along the lines' axis."""
    coils, h, w = y.shape
    n = np.arange(w) - w // 2
    f = np.exp(-2j * np.pi * np.outer(n, n) / w) / np.sqrt(w)
    cut = (f.conj().T * (np.abs(n) <= order)) @ f
    maps = maps @ cut.T
    hybrid = np.fft.ifftshift(np.where(mask, y, 0), axes=1)
    hybrid = np.fft.fftshift(np.fft.ifft(hybrid, axis=1, norm="ortho"), axes=1)
    out = np.zeros((h, w), np.complex128)
    on = np.flatnonzero(mask[0])
    for i in range(h):
        e = np.concatenate([f[on] * maps[c, i] for c in range(coils)])
        a = e.conj().T @ e + mu * np.eye(w)
        out[i] = np.linalg.solve(a, e.conj().T @ hybrid[:, i, on].ravel())
    return out


def test_generalized_is_the_dense_solution_and_cg_sense_with_all_harmonics():
    k, maps = noisy(coils=4, h=16, w=24)
    mask = columns(24, 2, 4, 16)
    kw: dict[str, Any] = {"max_iter": 200, "tol": 1e-7}
    r = solve(k, mask, "generalized", maps, harmonics=3, **kw)
    mu = float(r.info["lambda_absolute"][0])
    want = dense(wide(k[0]), mask.numpy() != 0, wide(maps[0]), 3, mu)
    err = error(r.image[0].numpy(), want)
    print(f"generalized smash: {err:.2e} against the dense solve")
    assert err < 1e-5
    assert (
        error(r.image[0].numpy(), dense(wide(k[0]), mask.numpy() != 0, wide(maps[0]), 2, mu)) > 1e-3
    )
    every = solve(k, mask, "generalized", maps, harmonics=12, **kw).image
    cg = solvers.solve("cg_sense", k * mask, mask=mask, maps=maps, **kw).image
    assert peak(every, cg) < 1e-5, "with every harmonic it is cg_sense"


def test_m4raw():
    k, maps = m4raw()
    mask, one = columns(256, 2, 24, 256), torch.ones(256, 256)
    for how in ("maps", "vd_auto", "generalized"):
        given = None if how == "vd_auto" else maps
        full = solve(k, one, how, given).image
        r = solve(k, mask, how, given)
        got = rel(r.image, full)
        print(f"smash {how} M4Raw R=2, 24 lines, against its own fully sampled image: {got:.4f}")
        assert r.status()[0] in ("converged", "max_iter") and got < 0.45


def test_masks_along_both_axes_in_one_call():
    k, maps = noisy(items=4, h=24, w=24)
    a, b = columns(24, 3, 7, 24), columns(24, 2, 4, 24)
    masks = torch.stack([a, b.T, b, a.T])
    many = solvers.solve("smash", k * masks[:, None], mask=masks, maps=maps).image
    for i in range(4):
        assert torch.equal(solve(k[i], masks[i], "maps", maps[i]).image, many[i])


def test_items_and_refusals():
    k, maps = noisy(items=2, h=20, w=24)
    masks = torch.stack([columns(24, 3, 7, 20), columns(24, 2, 6, 20)])
    for how in ("maps", "auto", "vd_auto"):
        given = maps if how == "maps" else None
        data = k * masks[:, None]
        whole = solvers.solve("smash", data, mask=masks, maps=given, calibration=how).image
        for i in range(2):
            one = given if given is None else given[i]
            assert torch.equal(solve(k[i], masks[i], how, one, threads=1).image, whole[i])
    mask = masks[0]
    with pytest.raises(ValueError, match="requires maps"):
        solve(k, mask, "maps")
    with pytest.raises(ValueError, match="does not read maps"):
        solve(k, mask, "auto", maps)
    with pytest.raises(ValueError, match="does not read the array composite"):
        solve(k, mask, "maps", maps, arrays={"composite": torch.ones(4) + 0j})
    with pytest.raises(ValueError, match="one composite weight for each of 4 coils"):
        solve(k, mask, "auto", arrays={"composite": torch.ones(3) + 0j})
    # Lines 1, 2, 4, 5, ... leave out the centre line 12, where the coils' phases are read.
    off = (torch.arange(24) % 3 != 0).float().expand(20, 24).contiguous()
    with pytest.raises(ValueError, match="centre of k-space, whose line the mask does not sample"):
        solve(k, off, "vd_auto")
    n = torch.tensor([1, 0.5j, -1, 0.2])
    given = solve(k, off, "vd_auto", arrays={"composite": n}, lam=LAM).image[0].numpy()
    want = reference(wide(k[0]), off[0].numpy() != 0, "vd_auto", weights=wide(n))
    assert error(given, want) < 1e-5
    with pytest.raises(ValueError, match="no two sampled lines"):
        solve(k, columns(24, 3, 0, 20), "vd_auto")
    with pytest.raises(ValueError, match="needs every R-th line"):
        solve(k, columns(24, 3, 7, 20) * (torch.arange(24) != 21), "auto")
    with pytest.raises(ValueError, match="whole lines"):
        solve(k, (torch.rand(20, 24) < 0.6).float(), "maps", maps)
    with pytest.raises(ValueError, match="calibration must be one of"):
        solve(k, mask, "SMASH", maps)


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
@pytest.mark.parametrize("how", ["maps", "auto", "vd_auto", "generalized"])
def test_cuda_agrees_with_the_host(how):
    k, maps = noisy(items=3, coils=5, h=36, w=48)
    mask = columns(48, 3, 9, 36)
    given = maps if how in ("maps", "generalized") else None
    host = solve(k, mask, how, given).image
    dev = solve(k.cuda(), mask.cuda(), how, None if given is None else given.cuda()).image
    err = peak(dev.cpu(), host)
    print(f"smash {how}: cuda against host {err:.2e}")
    assert err < 1e-4
