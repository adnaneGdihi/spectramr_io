"""``solver:pils``: coils that see disjoint boxes recovered exactly, the boxes against a NumPy search,
what happens when a coil sees more than its box, M4Raw, and CUDA against the host."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _kspace_problems import CUDA, error, ifft2c, noisy, wide
from _solver_problems import columns, fft2c, m4raw, peak, rel, rss
from spectramr_io import solvers


def localized(coils, h, w, spill=0.0):
    """``(kspace, coil images)`` of coils that each see ``w / coils`` pixels, the first box starting at
    pixel 3, and ``spill`` of the object elsewhere."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 1, h, w, dtype=torch.complex64, generator=g)
    width = w // coils
    sees = torch.full((coils, w), spill)
    for c in range(coils):
        sees[c, (3 + c * width + torch.arange(width)) % w] = 1
    images = x * sees[None, :, None]
    return fft2c(images), images


def solve(k, mask, **kw):
    return solvers.solve("pils", k * mask, mask=mask, **kw).outputs["coil_images"]


@pytest.mark.parametrize("rows", [False, True])
def test_localized_coils_are_recovered_exactly(rows):
    k, images = localized(4, 20, 32)
    mask = columns(32, 4, 9, 20)
    if rows:
        k, images, mask = (t.mT.contiguous() for t in (k, images, mask))
    for name, kw in {
        "located": {},
        # A box of 8 pixels from 3 is centred at 6.5.
        "given": {"arrays": {"centres": torch.tensor([6.5, 14.5, 22.5, 30.5])}},
    }.items():
        err = rel(solve(k, mask, **kw), images)
        print(f"pils rows={rows}, centres {name}: {err:.2e}")
        assert err < 1e-6
    # Boxes a few pixels off keep an alias in the object's place.
    wrong = {"centres": torch.tensor([10.5, 18.5, 26.5, 2.5])}
    assert rel(solve(k, mask, arrays=wrong), images) > 0.3


def test_the_error_is_what_a_coil_sees_outside_its_box():
    mask = columns(32, 4, 9, 20)
    errors = [rel(solve(k, mask), x) for k, x in (localized(4, 20, 32, s) for s in (0.0, 0.1, 0.3))]
    print(f"pils with 0, 0.1 and 0.3 of the object outside the box: {errors}")
    assert errors[0] < 1e-6 and 0.05 < errors[1] < errors[2]


def test_the_residual_is_the_energy_seen_outside_the_boxes():
    mask = columns(32, 4, 9, 20)
    shares = []
    for spill in (0.0, 0.1, 0.3):
        k, _ = localized(4, 20, 32, spill)
        r = solvers.solve("pils", k * mask, mask=mask)
        shares.append(float(r.info["residual"][0]))
    # The box of every coil in the image of the calibration lines alone.
    centre = np.zeros((4, 20, 32), np.complex128)
    centre[..., 12:21] = wide(k[0])[..., 12:21]
    seen = (np.abs(ifft2c(centre)) ** 2).sum(1)
    most = [max(np.roll(e, -s)[:8].sum() for s in range(32)) for e in seen]
    assert shares[2] == pytest.approx(1 - sum(most) / seen.sum(), rel=1e-5)
    assert shares[0] < shares[1] < shares[2], "9 lines blur the energy of an exact box, too"
    # The same boxes given say the same; without calibration lines nothing is known.
    k, _ = localized(4, 20, 32, 0.3)
    given = {"centres": torch.tensor([6.5, 14.5, 22.5, 30.5])}
    r = solvers.solve("pils", k * mask, mask=mask, arrays=given)
    assert float(r.info["residual"][0]) == pytest.approx(shares[2], rel=1e-6)
    bare = columns(32, 4, 0, 20)
    r = solvers.solve("pils", k * bare, mask=bare, arrays=given)
    assert torch.isnan(r.info["residual"][0])


def reference(y, r, first, band):
    """The lattice's aliased images times ``r``, cut to the brightest run of ``w / r`` pixels of the
    calibration lines' image."""
    w = y.shape[-1]
    lattice, centre = np.zeros_like(y), np.zeros_like(y)
    lattice[..., first::r] = y[..., first::r]
    centre[..., band] = y[..., band]
    aliased, seen = r * ifft2c(lattice), (np.abs(ifft2c(centre)) ** 2).sum(1)
    out = np.zeros_like(y)
    for c, energy in enumerate(seen):
        sums = [np.roll(energy, -s)[: w // r].sum() for s in range(w)]
        keep = (np.argmax(sums) + np.arange(w // r)) % w
        out[c][:, keep] = aliased[c][:, keep]
    return out


def test_it_is_the_numpy_search_and_cut():
    k, _ = noisy(coils=5, h=20, w=24, noise=0.02)
    mask = torch.zeros(20, 24)
    mask[:, 1::3] = 1
    mask[:, 9:16] = 1
    want = reference(wide(k[0] * mask), 3, 1, slice(9, 17))
    err = error(solve(k, mask)[0].numpy(), want)
    print(f"pils: {err:.2e} against numpy")
    assert err < 1e-5


def test_m4raw():
    k, _ = m4raw()
    mask = columns(256, 2, 24, 256)
    full, zero = rss(k), rel(rss(k * mask), rss(k))
    got = rel(solve(k, mask).abs().square().sum(1).sqrt(), full)
    print(f"pils M4Raw R=2: RSS error {got:.3f}, zero filled {zero:.3f}: its coils see it all")
    # Documented: a head array is no array for PILS.
    assert got > zero


def test_items_and_refusals():
    k, _ = noisy(items=2, h=20, w=24)
    masks = torch.stack([columns(24, 3, 7, 20), columns(24, 2, 6, 20)])
    whole = solvers.solve("pils", k * masks[:, None], mask=masks).outputs["coil_images"]
    for i in range(2):
        assert torch.equal(solve(k[i], masks[i], threads=1), whole[i])
    with pytest.raises(ValueError, match="do not tell where a coil sees"):
        solve(k, columns(24, 3, 0, 20))
    with pytest.raises(ValueError, match="must divide the 24 lines"):
        solve(torch.cat([k, k], 1), (torch.arange(24) % 5 == 2).float().expand(20, 24).contiguous())
    with pytest.raises(ValueError, match="one pixel for each of 4 coils"):
        solve(k, masks[0], arrays={"centres": torch.zeros(3)})
    for off in (-1.0, 24.0, 300.0):
        with pytest.raises(ValueError, match="centres are pixels from 0 to 23"):
            solve(k, masks[0], arrays={"centres": torch.tensor([3.0, 4.0, off, 5.0])})
    ends = solve(k, masks[1], arrays={"centres": torch.tensor([2.0, 3.0, 5.0, 6.0])})
    first = [
        next(i for i in range(24) if (sees[i] and not sees[i - 1]))
        for sees in (ends[0].abs().sum(1) > 0).tolist()
    ]
    assert first == [21, 22, 0, 1], "12 pixels each, moving with the centre"
    with pytest.raises(ValueError, match="needs every R-th line"):
        solve(k, masks[0] * (torch.arange(24) != 21))


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
def test_cuda_agrees_with_the_host():
    k, _ = noisy(items=3, coils=5, h=36, w=48)
    mask = columns(48, 3, 9, 36)
    centres = torch.tensor([3.0, 10.0, 24.0, 30.0, 46.0])
    for given in (None, centres):
        kw, on = (
            ({}, {})
            if given is None
            else ({"arrays": {"centres": v}} for v in (given, given.cuda()))
        )
        host, dev = solve(k, mask, **kw), solve(k.cuda(), mask.cuda(), **on)
        err = peak(dev.cpu(), host)
        print(f"pils: cuda against host {err:.2e}")
        assert err < 1e-5
