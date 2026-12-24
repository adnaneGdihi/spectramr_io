"""`ComplementaryRepMasking`'s `partial_fourier` block: the CUDA stage against the host's and against
the lines it must sample, and the partial-Fourier solvers on the mask it draws."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
from spectramr_io import gpu, solvers

torch = pytest.importorskip("torch")

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

NAME = "ComplementaryRepMasking"
N = 256
ACQUIRED = [(30, 225), (29, 227), (0, 256)]  # M4Raw T1/T2, M4Raw FLAIR, a fully acquired axis


def _options(side="positive", fraction=0.75, mode="same", center_fraction=0.094):
    pattern = {"name": "partial_fourier", "fraction": fraction, "side": side}
    return {"acceleration": 1.0, "center_fraction": center_fraction, "mode": mode, "seed": 3,
            "pattern": pattern}  # fmt: skip


def _block(window, side, fraction):
    """The rule, stated apart from the library: the share of the lines, and at least through DC."""
    lo, hi = window
    k = round((hi - lo) * fraction)
    return (hi - max(k, hi - N // 2), hi) if side == "positive" else (lo, lo + max(k, 129 - lo))


def _kspace(dtype=torch.complex64, slices=2):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(len(ACQUIRED), 2, 6, N, slices, 2, generator=g, dtype=torch.float64)
    x = torch.view_as_complex(x) if dtype.is_complex else x[..., 0]
    for item, (lo, hi) in zip(x, ACQUIRED, strict=True):
        item[..., :lo, :] = 0
        item[..., hi:, :] = 0
    return x.to(dtype)


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32])
@pytest.mark.parametrize("fraction", [0.5, 0.625, 0.75])
@pytest.mark.parametrize("side", ["positive", "negative"])
def test_the_device_keeps_one_run_of_each_items_acquired_lines(side, fraction, dtype):
    x = _kspace(dtype).cuda()
    opts = _options(side, fraction, center_fraction=0.0)
    out = gpu_stage.stage(NAME, {"input": x, "file_id": ["a", "b", "c"]}, opts).check()
    lines = torch.arange(N)
    for k, window in enumerate(ACQUIRED):
        start, end = _block(window, side, fraction)
        want = ((lines >= start) & (lines < end)).float()
        assert torch.equal(out["mask"][k].cpu(), want[None, None, :, None].expand(1, 6, N, 2))
        assert out["realised_acceleration"][k].item() == pytest.approx(
            (window[1] - window[0]) / (end - start)
        )
    assert torch.equal(out["input"], x * out["mask"])
    assert torch.equal(out["measured_kspace"], out["input"])


@GPU
@pytest.mark.parametrize("mode", ["same", "full_target", "complementary"])
@pytest.mark.parametrize("side", ["positive", "negative"])
def test_the_device_equals_the_host(side, mode):
    T = pytest.importorskip("spectramr.data.plane")
    from spectramr.data.plane.project.complementary_rep_masking import (
        ComplementaryRepMasking as Shell,
    )

    class Stage(Shell):
        def _plane_options(self):
            return opts

    x, opts, fids = _kspace(), _options(side, mode=mode), ["a", 7, "c"]
    dev = gpu_stage.stage(NAME, {"input": x.cuda(), "file_id": fids}, opts).check()
    for k, fid in enumerate(fids):
        s = Stage()(T.Subject(input=T.ScalarImage(tensor=x[k]), file_id=fid))
        for key in ("input", "mask", "loss_mask", "support_mask", "measured_kspace"):
            assert torch.equal(dev[key][k].cpu(), s[key].data), (key, fid)
        assert dev["realised_acceleration"][k].item() == float(s["realised_acceleration"])


@GPU
def test_the_device_masks_the_measured_repetition_and_not_its_reference():
    """An M4Raw item: `kspace` is the repetition average, acquired on other lines here."""
    x = _kspace()[:1].cuda()
    batch = {"input": x, "measured_kspace": x, "kspace": torch.ones_like(x), "file_id": ["a"]}
    out = gpu_stage.stage(NAME, batch, _options()).check()
    assert out["mask"][0, 0, 0, :, 0].nonzero().flatten().tolist() == list(range(79, 225))
    assert torch.equal(out["input"], x * out["mask"])
    assert torch.equal(out["measured_kspace"], out["input"])


@GPU
def test_the_device_refuses_a_block_that_misses_the_centre():
    x = _kspace()[:1].cuda()
    batch = {"input": x, "file_id": ["scan"]}
    with pytest.raises(ValueError, match="scan.*whole center_fraction block"):
        gpu_stage.stage(NAME, batch, _options(fraction=0.625, center_fraction=0.25)).check()
    x[..., :140, :] = 0
    with pytest.raises(ValueError, match="does not hold the centre line"):
        gpu_stage.stage(NAME, batch, _options(center_fraction=0.0)).check()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU)])
@pytest.mark.parametrize("side", ["positive", "negative"])
@pytest.mark.parametrize(("method", "bound"), [("homodyne", 0.5), ("pocs_pf", 0.75)])
def test_the_solvers_take_the_block_and_restore_what_it_left_out(method, bound, side, device):
    """A real object with a smooth phase: the error of the zero-filled block shrinks. POCS stops at
    about 0.54 of it, also without a phase; homodyne reaches 0.2."""
    t = torch.linspace(-1, 1, N, device=device)
    y, x = torch.meshgrid(t, t, indexing="ij")
    obj = ((x**2 + y**2 < 0.5) * 1.0 + ((x - 0.2) ** 2 + y**2 < 0.05) * 1.0).to(torch.complex64)
    img = (obj * torch.exp(1j * (0.6 * x + 0.3 * y)))[None, None]

    def dft(z, back=False):
        f = torch.fft.ifft2 if back else torch.fft.fft2
        z = f(torch.fft.ifftshift(z, dim=(-2, -1)), norm="ortho")
        return torch.fft.fftshift(z, dim=(-2, -1))

    lines = torch.arange(N, device=device)
    window = (lines >= 30) & (lines < 225)
    start, end = _block((30, 225), side, 0.75)
    mask = ((lines >= start) & (lines < end)).float().expand(N, N)
    k = dft(img) * window
    full, zero = dft(k, back=True), dft(k * mask, back=True)
    r = solvers.solve(method, k * mask, mask=mask, pe_axis="w")
    err = (r.outputs["coil_images"] - full).norm()
    assert err < bound * (zero - full).norm()
