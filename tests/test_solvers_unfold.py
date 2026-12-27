"""``solver:unfold``: a still object recovered exactly from one coil, the filter against a float64
NumPy DFT over the frames, what it does to motion, and CUDA against the host."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import dft2, lattice, moving
from _kspace_problems import CUDA, error, noisy, wide
from _solver_problems import m4raw, peak, rel, rss
from spectramr_io import solvers


def solve(k, mask, **kw):
    return solvers.solve("unfold", k * mask[..., None, :, :], mask=mask, **kw).outputs["kspace"]


@pytest.mark.parametrize(("frames", "r"), [(8, 2), (9, 3), (12, 4)])
def test_a_still_object_is_recovered_from_one_coil(frames, r):
    k, _ = noisy(coils=1, h=16, w=24)
    k = k.expand(frames, 1, 16, 24).contiguous()
    for mask in (lattice(frames, 24, r, h=16), lattice(frames, 16, r, h=24).mT.contiguous()):
        err = rel(solve(k, mask), k)
        print(f"unfold R={r}, {frames} frames, one coil: {err:.2e}")
        assert err < 1e-6


def reference(y, mask, r, stop, rise):
    """``r`` times the zero-filled series, its temporal spectrum multiplied by 0 within ``stop / 2``
    of ``j / r`` cycles per frame, ``j = 1..r - 1``, and by a raised cosine beyond."""
    n = len(y)
    f = np.fft.fftfreq(n)
    away = np.min([np.abs((f - j / r + 0.5) % 1 - 0.5) for j in range(1, r)], 0) - stop / 2
    gain = np.where(away <= 1e-9, 0, 0.5 - 0.5 * np.cos(np.pi * np.clip(away / rise, 0, 1)))
    spectrum = np.fft.fft(r * y * mask[:, None], axis=0) * gain[:, None, None, None]
    return np.fft.ifft(spectrum, axis=0), gain


def test_a_change_slower_than_the_filter_band_is_recovered():
    """The copy of a change at f cycles per frame lies f from the alias frequency: up to half the
    stopband it is removed whole, beyond it a part stays."""
    k, _ = noisy(coils=1, h=16, w=24)
    turn = 2 * torch.pi * torch.arange(16)[:, None, None, None] / 16
    errors = []
    for cycles in (1, 3):
        breathing = k * (1 + 0.5 * torch.cos(cycles * turn))
        got = solve(breathing, lattice(16, 24, 2, h=16), stopband=0.15, transition=0.05)
        errors.append(rel(got, breathing))
    print(f"unfold of a change at 1/16 and 3/16 cycles per frame: {errors}")
    assert errors[0] < 1e-6 and errors[1] > 0.1


def test_it_is_the_numpy_filter():
    frames, r = 16, 2
    _, _, maps, truth = moving(frames=frames)
    k = dft2(maps.to(torch.complex128) * truth[:, None]).to(torch.complex64)
    mask = lattice(frames, 24, r)
    want, gain = reference(wide(k), mask.numpy(), r, 0.15, 0.08)
    got = solve(k, mask, stopband=0.15, transition=0.08)
    err = error(got.numpy(), want)
    print(f"unfold: {err:.2e} against numpy; gains {np.round(gain, 3)}")
    assert err < 1e-6
    # The notch of another alias frequency is another filter.
    assert error(got.numpy(), reference(wide(k), mask.numpy(), 3, 0.15, 0.08)[0]) > 0.05
    moved, zero = rel(rss(got), rss(k)), rel(rss(2 * k * mask[:, None]), rss(k))
    print(f"unfold of a moving disc, R=2: RSS error {moved:.4f}, zero filled times 2 {zero:.4f}")
    assert moved < zero


def test_what_moves_at_the_alias_frequency_is_lost():
    k, _ = noisy(coils=1, h=16, w=24)
    flicker = k * torch.tensor([1.0, -1.0] * 4)[:, None, None, None]
    got = solve(flicker, lattice(8, 24, 2, h=16))
    # At Nyquist object and alias change places: the filter keeps the alias.
    assert rel(got, flicker) > 0.9


def test_m4raw_with_simulated_interleaving():
    k, _ = m4raw()
    k = k.expand(8, 4, 256, 256).contiguous()  # SIMULATED: one slice repeated as eight frames
    mask = lattice(8, 256, 2, h=256)
    err = rel(solve(k, mask), k)
    print(f"unfold M4Raw, one still slice as a simulated series, R=2: {err:.2e}")
    assert err < 1e-6


def test_series_and_refusals():
    k, _ = noisy(items=2, h=16, w=24)
    k = k[:, None].expand(2, 6, 4, 16, 24).contiguous()
    k = k * torch.linspace(1, 1.4, 6)[:, None, None, None]
    mask = lattice(6, 24, 3, h=16)
    whole = solve(k, mask)
    for i in range(2):
        assert torch.equal(solve(k[i], mask, threads=1), whole[i])
    with pytest.raises(ValueError, match="a mask for each frame"):
        solvers.solve("unfold", k * mask[0], mask=mask[0])
    with pytest.raises(ValueError, match="leave part of an alias at rest"):
        solve(k, lattice(6, 24, 4, h=16))
    with pytest.raises(ValueError, match="leave calibration lines out"):
        solve(k, lattice(6, 24, 3, centre=5, h=16))
    with pytest.raises(ValueError, match="reach the frequency 0"):
        solve(k, mask, stopband=0.7)
    with pytest.raises(ValueError, match="whole lines"):
        solve(k, (torch.rand(6, 16, 24) < 0.5).float())
    with pytest.raises(ValueError, match="does not read maps"):
        solve(k, mask, maps=torch.ones(4, 16, 24, dtype=torch.complex64))


@pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
def test_cuda_agrees_with_the_host():
    k = moving(frames=12)[0][None].expand(2, -1, -1, -1, -1).contiguous()
    mask = lattice(12, 24, 3)
    err = peak(solve(k.cuda(), mask.cuda()).cpu(), solve(k, mask))
    print(f"unfold: cuda against host {err:.2e}")
    assert err < 1e-5
