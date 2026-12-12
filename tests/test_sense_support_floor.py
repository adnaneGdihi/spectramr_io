"""The one SENSE combine (`coils::combine::sense_floor_threads`, `coil_combine_sense`'s rule):
`sum conj(S) x / max(sum |S|^2, 1e-2 * plane peak)`. Outside the map support the stage's former
`+ 1e-8` reached hundreds of times the in-object image; the floor keeps it bounded, and inside the
support the result is the unfloored ratio (lanes/REPIN.md, L9e SENSE floor row).
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import gpu  # noqa: E402

C, D, H, W = 8, 2, 32, 32
FRAC = 1e-2


def _fixture(seed=3):
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    inside = (yy - H / 2) ** 2 + (xx - W / 2) ** 2 < (H / 3) ** 2
    shape = (C, D, H, W)
    maps = (g.standard_normal(shape) + 1j * g.standard_normal(shape)) / np.sqrt(2 * C)
    maps = np.where(inside, maps, 1e-4 * maps).astype(np.complex64)
    img = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
    return img, maps, inside


def _reference(img, maps, eps=None):
    s, x = maps.astype(np.complex128), img.astype(np.complex128)
    num = (s.conj() * x).sum(0)
    den = (np.abs(s) ** 2).sum(0)
    if eps is not None:
        return num / (den + eps)
    floor = FRAC * den.max(axis=(-2, -1), keepdims=True)
    return num / np.maximum(den, floor)


def test_support_free_pixels_stay_bounded_and_the_support_is_the_plain_ratio():
    img, maps, inside = _fixture()
    out = np.empty(img.shape[1:], np.complex64)
    nat.sense_combine_into(img, maps, out)
    ref = _reference(img, maps)
    assert np.abs(out - ref).max() <= 1e-5 * np.abs(ref).max()
    peak_in = np.abs(out[:, inside]).max()
    assert np.abs(out[:, ~inside]).max() <= peak_in
    # The retired `+ 1e-8` rule on the same data, for the record of what the floor removes.
    assert np.abs(_reference(img, maps, eps=1e-8)[:, ~inside]).max() > 100 * peak_in
    plain = _reference(img, maps, eps=0.0)
    den = (np.abs(maps.astype(np.complex128)) ** 2).sum(0)
    held = den >= FRAC * den.max(axis=(-2, -1), keepdims=True)
    assert inside.sum() * D <= held.sum()
    assert np.abs(out[held] - plain[held]).max() <= 1e-5 * np.abs(plain[held]).max()


def test_the_floor_is_per_plane_and_thread_invariant():
    img, maps, _ = _fixture(4)
    maps[:, 1] *= 1e3  # one plane's scale must not set the other's floor
    one, many = (np.empty(img.shape[1:], np.complex64) for _ in range(2))
    nat.sense_combine_into(img, maps, one, threads=1)
    nat.sense_combine_into(img, maps, many, threads=4)
    assert np.array_equal(one.view(np.uint32), many.view(np.uint32))
    ref = _reference(img, maps)
    assert np.abs(one - ref).max() <= 1e-5 * np.abs(ref).max()


@pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
def test_device_sense_floor_matches_the_host_and_stays_bounded():
    from spectramr.data.plane.project.kspace_coil_transforms import CoilCombineTransform
    from test_stage_cuda_coil_stages import _assert_close, _host_and_device

    b = 3
    planes = [_fixture(10 + k) for k in range(b)]
    inside = planes[0][2]
    # (B, C, H, W, D) k-space of the coil images; the maps in the same layout.
    img = np.stack([np.moveaxis(p[0], 1, -1) for p in planes])
    maps = np.ascontiguousarray(np.stack([np.moveaxis(p[1], 1, -1) for p in planes]))
    k = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(img, (2, 3)), norm="ortho", axes=(2, 3)), (2, 3)
    )
    entries = {"input": torch.from_numpy(np.ascontiguousarray(k, np.complex64)),
               "sensitivity_complex": torch.from_numpy(maps)}  # fmt: skip
    stage = CoilCombineTransform(method="sense", keys=["input"])
    want, dev = _host_and_device("CoilCombineTransform", stage, entries)
    _assert_close(want, dev)
    w = want["input"]
    w = (w["data"] if isinstance(w, dict) else w).numpy()
    kc = w[:, 0] + 1j * w[:, 1] if not np.iscomplexobj(w) else w[:, 0]
    x = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(kc, (1, 2)), norm="ortho", axes=(1, 2)), (1, 2)
    )
    assert np.abs(x[:, ~inside]).max() <= np.abs(x[:, inside]).max()
