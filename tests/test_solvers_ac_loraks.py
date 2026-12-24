"""``solver:ac_loraks`` against a float64 NumPy fit written from the S matrix, on data whose smooth
phase the C matrix (``pruno``) cannot use, and CUDA against the host."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _loraks_reference import real_s, smooth_phase
from _solver_problems import columns, fft2c, peak, rel, rss
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def planted(h=24, w=24, coils=4, seed=0):
    """Coil k-space of a real image times coils of 3 x 3 taps, circular, its peak at the grid's
    centre: the image has a mean and the middle tap leads."""
    g = torch.Generator().manual_seed(seed)
    image = fft2c((torch.randn(h, w, generator=g) + 8 / (h * w) ** 0.5).to(torch.complex64))
    taps = torch.randn(coils, 3, 3, dtype=torch.complex64, generator=g)
    taps[:, 1, 1] += 3
    k = torch.zeros(coils, h, w, dtype=torch.complex64)
    for i in range(3):
        for j in range(3):
            k += taps[:, i, j, None, None] * torch.roll(image, (1 - i, 1 - j), (0, 1))
    return k


def partial(w=32, first=12):
    """Columns from ``first``: a partial Fourier mask."""
    return (torch.arange(w) >= first).float().expand(w, w).contiguous()


def mirrored(x):
    """``conj x(-k)`` about the centre ``(h // 2, w // 2)``."""
    h, w = x.shape[-2:]
    r, q = (2 * (h // 2) - np.arange(h)) % h, (2 * (w // 2) - np.arange(w)) % w
    return x[..., r, :][..., q].conj()


def reference(y, mask, size, threshold):
    """From Haldar's real S matrix (``_loraks_reference``), odd sides: ``V`` its right singular
    vectors under ``threshold`` on the block of columns that the mask and its mirror both sample;
    the sampled values held, the rest minimising ``||S(x) V||`` over circular ``k``."""
    y = y.astype(np.complex128)
    both = mask * mirrored(mask).real
    centre = lo = hi = mask.shape[-1] // 2
    while lo > 0 and both[0, lo - 1]:
        lo -= 1
    while hi + 1 < len(both[0]) and both[0, hi + 1]:
        hi += 1
    assert lo < centre < hi and hi - centre == centre - lo
    _, sv, vh = np.linalg.svd(real_s((y * mask)[..., lo : hi + 1], size)[0], full_matrices=False)
    null = vh[sv < threshold * sv[0]]
    half, taps = size // 2, null.shape[1] // 2
    kernels = (null[:, :taps] + 1j * null[:, taps:]).reshape(len(null), len(y), size, size)

    def apply(x):
        # Row k of S times a null vector is a(k) - conj a(-k), a its circular convolution with x.
        shifted = np.stack(
            [
                np.roll(x, (a, b), (1, 2))
                for a in range(-half, half + 1)
                for b in range(-half, half + 1)
            ]
        )
        a = np.einsum("jcab,abchw->jhw", kernels, shifted.reshape(size, size, *x.shape))
        v = (a - a[:, ::-1, ::-1].conj()).ravel()
        return np.concatenate([v.real, v.imag])

    free = np.flatnonzero(np.broadcast_to(mask == 0, y.shape))
    columns_ = []
    for value in (1.0, 1j):
        for at in free:
            e = np.zeros(y.size, np.complex128)
            e[at] = value
            columns_.append(apply(e.reshape(y.shape)))
    fit = np.linalg.lstsq(np.stack(columns_, 1), -apply(y * mask), rcond=None)[0]
    out = (y * mask).ravel()
    out[free] = fit[: len(free)] + 1j * fit[len(free) :]
    return out.reshape(y.shape)


def fill(y, mask, method="ac_loraks", **kw):
    return solvers.solve(method, y, mask=mask, **kw).outputs["kspace"]


@pytest.mark.parametrize("shape", [(15, 15), (17, 21)])
def test_ac_loraks_is_the_numpy_fit(shape):
    k = planted(*shape, seed=1)
    g = torch.Generator().manual_seed(7)
    k = k + 0.02 * k.abs().mean() * torch.randn(k.shape, dtype=torch.complex64, generator=g)
    mask = columns(shape[1], 3, 9, shape[0])
    y = k * mask
    kw = {"window_h": 3, "window_w": 3, "threshold": 0.05}
    want = reference(y.numpy(), mask.numpy(), 3, 0.05)
    # Run to CG's limit.
    r = solvers.solve("ac_loraks", y, mask=mask, max_iter=2000, tol=0.0, **kw)
    centre = (float(r.info["mirror_centre_row"]), float(r.info["mirror_centre_column"]))
    assert centre == (shape[0] // 2, shape[1] // 2)
    got = r.outputs["kspace"].numpy()
    err = float(np.abs(got - want).max() / np.abs(want).max())
    print(f"ac_loraks {shape}: {err:.2e} against numpy")
    assert err < 1e-3


def test_the_phase_constraint_recovers_partial_fourier_as_the_float64_fit_does():
    """The bounds are multiples of the error of ``reference`` on the same data."""
    k, mask = planted(15, 15), partial(15, 3)
    y = k * mask
    kw = {"window_h": 3, "window_w": 3, "threshold": 3e-3}
    want = torch.from_numpy(reference(y.numpy(), mask.numpy(), 3, 3e-3)).to(torch.complex64)
    exact = rel(want, k)
    for factor, stop in ((100, {}), (10, {"max_iter": 400, "tol": 0.0})):
        got = fill(y, mask, **kw, **stop)
        print(
            f"partial Fourier {stop}: {rel(got, k):.2e}, to the fit {rel(got, want):.2e}, fit {exact:.2e}"
        )
        assert rel(got, k) <= factor * exact and rel(got, want) <= factor * exact
    theirs = rel(fill(y, mask, "pruno", max_iter=400, tol=0.0, **kw), k)
    assert exact < 1e-5 and theirs > 0.1


def test_ac_loraks_reconstructs_an_off_centre_echo_like_a_centred_one():
    k = torch.from_numpy(smooth_phase(48)).to(torch.complex64)
    mask, offset = partial(48, 16), (8, -3)
    # Noiseless data: the default threshold is one for noisy data.
    kw = {"threshold": 0.02}
    centred = solvers.solve("ac_loraks", k * mask, mask=mask, **kw)
    off_mask = mask.roll(offset, (-2, -1))
    off = solvers.solve("ac_loraks", k.roll(offset, (-2, -1)) * off_mask, mask=off_mask, **kw)
    a, b = (rss(r.outputs["kspace"]) for r in (centred, off))
    zero = rel(rss(k * mask), rss(k))
    print(f"centred {rel(a, rss(k)):.3e} off {rel(b, rss(k)):.3e} zero-filled {zero:.3e}")
    assert rel(a, rss(k)) < 0.2 * zero
    assert rel(b, a) < 0.15 * zero
    assert float(off.info["mirror_centre_row"]) == 32
    assert float(off.info["mirror_centre_column"]) == 21


def test_batch_and_threads_do_not_change_an_item():
    mask = columns(24, 3, 15, 24)
    a, b = planted() * mask, 1e3 * planted(seed=1) * mask
    batch = torch.stack([a, torch.zeros_like(a), b])
    whole = solvers.solve("ac_loraks", batch, mask=mask, threads=8)
    assert whole.status()[1] == "no_signal"
    out = whole.outputs["kspace"]
    assert not out[1].any()
    assert torch.equal(out[0], fill(a, mask, threads=1))
    assert torch.equal(out[2], fill(b, mask, threads=1))


def test_refusals():
    k = planted()
    with pytest.raises(ValueError, match="ac_loraks: requires mask"):
        solvers.solve("ac_loraks", k)
    with pytest.raises(ValueError, match="ac_loraks: threshold must be"):
        fill(k, partial(24, 9), threshold=1.0)
    with pytest.raises(ValueError, match="ac_loraks"):
        fill(k, partial(24, 12))
    with pytest.raises(ValueError, match="ac_loraks: item 0.*not two samples inside"):
        fill(k, partial(24, 11))


def test_a_peak_outside_the_central_block_is_found():
    """Peak at column 25 of 32, columns 17 up sampled: the centre column is not."""
    y = planted(32, 32).roll(9, -1) * partial(32, 17)
    r = solvers.solve("ac_loraks", y, mask=partial(32, 17), window_h=3, window_w=3)
    assert float(r.info["mirror_centre_column"]) == 25
    assert torch.isfinite(r.outputs["kspace"].abs()).all()


def test_the_share_of_samples_without_a_partner_is_reported():
    """About (16, 19) of 32 x 32 the mirrors of columns 0..6 and of row 0 are off the grid: 227 of
    the 320 unmeasured."""
    mask = partial(32, 10)
    y = planted(32, 32).roll(3, -1) * mask
    r = solvers.solve("ac_loraks", y, mask=mask, window_h=3, window_w=3)
    assert float(r.info["unpartnered_share"]) == pytest.approx(227 / 320)
    found = r.info["quality"]["unpartnered_share"]
    assert found["value"] == pytest.approx(227 / 320) and found["ok"] is False


def test_the_quality_checks_count_the_mirrored_coils_as_coils():
    mask = columns(32, 3, 12, 32)
    q = solvers.check("ac_loraks", planted(32, 32) * mask, mask=mask)["quality"]
    assert q["reduction_over_coils"]["value"] == pytest.approx(3 / 8)
    # Columns 11..21 are sampled with their mirrors, row 0 has none: 27 x 7 windows of 5 x 5.
    both = mask[0].numpy() * mask[0].numpy()[(32 - np.arange(32)) % 32]
    lo = hi = 16
    while both[lo - 1]:
        lo -= 1
    while both[hi + 1]:
        hi += 1
    windows = (31 - 4) * (hi - lo + 1 - 4)
    assert q["calibration_equations_per_unknown"]["value"] == pytest.approx(windows / 200)


def test_a_small_block_is_named_after_the_mirror_and_before_it():
    with pytest.raises(
        ValueError, match=r"both sample, .* is 23 x 5 .* around that sample is 24 x 14"
    ):
        fill(planted(), partial(24, 10), window_h=5, window_w=5)


@pytest.mark.parametrize("method", ["ac_loraks", "pruno"])
def test_the_objective_is_the_squared_norm_of_the_null_operations(method):
    g = torch.Generator().manual_seed(3)
    k = planted(15, 15, seed=2)
    k = k + 0.02 * k.abs().mean() * torch.randn(k.shape, dtype=torch.complex64, generator=g)
    mask = columns(15, 3, 9, 15)
    r = solvers.solve(method, k * mask, mask=mask, window_h=3, window_w=3, threshold=0.05)
    z = r.outputs["kspace"].numpy().astype(np.complex128)
    both = mask.numpy()[0]
    if method == "ac_loraks":
        both = both * both[(14 - np.arange(15)) % 15]
        z = np.concatenate([z, mirrored(z)])
    lo = hi = 7
    while lo > 0 and both[lo - 1]:
        lo -= 1
    while hi < 14 and both[hi + 1]:
        hi += 1
    taps = [np.roll(z, (-a, -b), (1, 2)) for a in range(3) for b in range(3)]
    taps = np.stack(taps, 1).reshape(len(z) * 9, 15, 15)
    rows = taps[:, : 15 - 2, lo : hi - 1].reshape(len(taps), -1).T
    _, sv, vh = np.linalg.svd(rows, full_matrices=False)
    null = vh[sv < 0.05 * sv[0]].conj()
    want = float((np.abs(null @ taps.reshape(len(taps), -1)) ** 2).sum())
    got = float(r.info["objective"])
    print(f"{method}: objective {got:.6e}, ||N z||^2 {want:.6e}")
    assert got == pytest.approx(want, rel=1e-2)


@CUDA
def test_cuda_agrees_with_the_host():
    """The bound of the row ``solver:ac_loraks`` of ``precision_table.rs``."""
    mask = partial(32, 10)
    batch = torch.stack([planted(32, 32), planted(32, 32, seed=1)]) * mask
    host = fill(batch, mask)
    dev = fill(batch.cuda(), mask.cuda())
    err = max(peak(d, h) for d, h in zip(dev.cpu(), host, strict=True))
    print(f"ac_loraks: cuda against host {err:.2e}")
    assert err < 1e-3


@CUDA
def test_cuda_sizes_its_scratch_for_a_block_larger_round_the_peak():
    """Peak at column 25: three columns round the grid's centre, thirteen round the peak."""
    mask = partial(32, 19)
    mask[:, 15:18] = 1
    y = planted(32, 32).roll(9, -1) * mask
    host = fill(y, mask, window_h=3, window_w=3)
    dev = fill(y.cuda(), mask.cuda(), window_h=3, window_w=3)
    assert peak(dev.cpu(), host) < 1e-3
