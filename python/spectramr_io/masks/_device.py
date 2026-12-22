"""Poisson-disc, SLE-budget and k-t masks as tensors: the device half of masks SSOT M8.

A CPU tensor runs the host and a CUDA tensor the device kernels, bitwise the host's per
``(seed, index)``, with no host-built mask, no upload and no copy back, and never falls back to the
host. The kernels cannot raise, so
each launch writes an ``int32`` status per mask; ``check=True`` (the default) reads it with one
small copy and raises the host's refusal, ``check=False`` leaves it to the caller.
"""

from __future__ import annotations

import numpy as np
import torch

from spectramr_io import _native, dispatch
from spectramr_io.masks import backend, placed

_masks = _native._masks

__all__ = ["bisect_radius", "kt_batch", "poisson_batch", "sle_budget_batch"]

_POISSON = {
    1: "calib must lie inside support",
    2: "the calibration region fills the bin budget; lower center_fraction",
    3: "count exceeds the supported bins",
}
_SLE = {
    1: "n_points exceeds the allowed bins",
    2: f"SLE budget mask reached its {4096}-shot cap before n_points bins",
}


def _launch(t: torch.Tensor) -> tuple[int, int]:
    return dispatch.frame(t.device)


def _grid(name: str, t: torch.Tensor) -> torch.Tensor:
    if t.ndim != 2:
        raise ValueError(f"{name} must be a (H, W) grid, got shape {tuple(t.shape)}")
    return t.to(torch.uint8).contiguous()


def _raise(status: torch.Tensor, reasons: dict[int, str], what: str) -> None:
    bad = int(status.max()) if status.numel() else 0
    if bad:
        item = int((status != 0).nonzero()[0])
        raise ValueError(f"{what}: batch item {item}: {reasons.get(bad, f'status {bad}')}")


def poisson_batch(
    support: torch.Tensor,
    calib: torch.Tensor,
    count: int,
    radius: float,
    batch: int,
    seed: int,
    first_index: int = 0,
    density_slope: float = 3.0,
    *,
    check: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(masks [B, H, W] bool, topups [B] int32, status [B] int32 or None)``: ``_draw_poisson``
    of samples ``first_index .. first_index + B`` of the stream ``seed``. The status exists only
    on CUDA, where ``check=False`` leaves reading it to the caller."""
    kind = backend(support, calib, op="poisson")
    if kind == "cpu":
        m, t = _masks.poisson_masks(
            dispatch.resolved(support).numpy().astype(bool), dispatch.resolved(calib).numpy().astype(bool), count, radius, batch, seed,
            first_index, density_slope,
        )  # fmt: skip
        return torch.from_numpy(m), torch.from_numpy(t.astype(np.int32)), None
    s, c = _grid("support", support), _grid("calib", calib)
    if s.shape != c.shape:
        raise ValueError(f"shape mismatch: support {tuple(s.shape)} vs calib {tuple(c.shape)}")
    (h, w), dev = s.shape, s.device
    out = torch.empty((batch, h, w), dtype=torch.uint8, device=dev)
    words = _masks.gpu_poisson_scratch_words(h * w)
    scratch = torch.empty(batch * words, dtype=torch.int32, device=dev)
    status = torch.empty(batch, dtype=torch.int32, device=dev)
    topups = torch.empty(batch, dtype=torch.int32, device=dev)
    _masks.gpu_poisson_masks(
        _launch(s)[0], _launch(s)[1], s.data_ptr(), c.data_ptr(), h, w, count, float(radius),
        float(density_slope), seed, first_index, out.data_ptr(), scratch.data_ptr(),
        status.data_ptr(), topups.data_ptr(), batch,
    )  # fmt: skip
    if check:
        _raise(status, _POISSON, "poisson_batch")
    return out.bool(), topups, status


def bisect_radius(allowed: torch.Tensor, need: int, density_slope: float = 3.0) -> torch.Tensor:
    """The bisected radius (float64 scalar tensor) whose saturated set on ``allowed`` holds
    ``need`` bins; on CUDA it stays on the device."""
    if backend(allowed, op="poisson") == "cpu":
        return torch.tensor(_masks.poisson_radius(dispatch.resolved(allowed).numpy().astype(bool), need, density_slope))
    a = _grid("allowed", allowed)
    h, w = a.shape
    if not 1 <= need <= int(a.sum()):
        raise ValueError(f"need must be in [1, {int(a.sum())}] (the allowed bins), got {need}")
    none = torch.zeros_like(a)
    out = torch.empty(1, dtype=torch.float64, device=a.device)
    scratch = torch.empty(_masks.gpu_poisson_scratch_words(h * w), dtype=torch.int32, device=a.device)
    kept = torch.empty(h * w, dtype=torch.uint8, device=a.device)
    _masks.gpu_poisson_radius(
        *_launch(a), a.data_ptr(), none.data_ptr(), h, w, need, float(density_slope),
        scratch.data_ptr(), kept.data_ptr(), out.data_ptr(),
    )  # fmt: skip
    return out[0]


def sle_budget_batch(
    grid: tuple[int, int],
    n_points: torch.Tensor,
    seeds: torch.Tensor,
    allowed: torch.Tensor | None = None,
    *,
    check: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(masks [B, H, W] bool, shots [B] int32, status [B] int32)`` of ``sle_budget``: mask ``b``
    holds ``n_points[b]`` bins of ``allowed[b]`` (``[B, H, W]``, all bins when ``None``) drawn from
    the stream ``seeds[b]`` (64-bit words). On CPU a mask with a status is left zero, where the device
    leaves the bins found so far."""
    kind = backend(n_points, seeds, *([] if allowed is None else [allowed]), op="sle")
    if seeds.dtype not in (torch.int64, getattr(torch, "uint64", torch.int64)):
        raise ValueError(f"seeds must hold 64-bit words (int64 or uint64), got {seeds.dtype}")
    if kind == "cpu":
        return _sle_host(grid, n_points, seeds, allowed, check)
    (h, w), dev, b = grid, n_points.device, n_points.numel()
    n = n_points.to(torch.int64).contiguous()
    sd = seeds.contiguous()
    al = 0
    if allowed is not None:
        a = allowed.to(torch.uint8).contiguous()
        if tuple(a.shape) != (b, h, w):
            raise ValueError(f"allowed must be {(b, h, w)}, got {tuple(a.shape)}")
        al = a.data_ptr()
    out = torch.empty((b, h, w), dtype=torch.uint8, device=dev)
    scratch = torch.empty(b * _masks.gpu_sle_scratch_bytes(h, w), dtype=torch.uint8, device=dev)
    shots = torch.empty(b, dtype=torch.int32, device=dev)
    status = torch.empty(b, dtype=torch.int32, device=dev)
    _masks.gpu_sle_budget(
        *_launch(n), sd.data_ptr(), n.data_ptr(), al, h, w, out.data_ptr(), scratch.data_ptr(),
        shots.data_ptr(), status.data_ptr(), b,
    )  # fmt: skip
    if check:
        _raise(status, _SLE, "sle_budget_batch")
    return out.bool(), shots, status


def _sle_host(grid, n_points, seeds, allowed, check):
    (h, w), b = grid, n_points.numel()
    out = np.zeros((b, h, w), np.uint8)
    shots, status = np.zeros(b, np.int32), np.zeros(b, np.int32)
    al = None
    if allowed is not None:
        al = np.ascontiguousarray(allowed.to(torch.uint8).numpy())
        if al.shape != (b, h, w):
            raise ValueError(f"allowed must be {(b, h, w)}, got {al.shape}")
    n = np.ascontiguousarray(n_points.to(torch.int64).numpy())
    sd = np.ascontiguousarray(seeds.numpy().astype(np.int64, copy=False)).view(np.uint64)
    _masks.sle_budget_masks_into(h, w, n, sd, out, shots, status, al)
    st = torch.from_numpy(status)
    if check:
        _raise(st, _SLE, "sle_budget_batch")
    return torch.from_numpy(out).bool(), torch.from_numpy(shots), st


def kt_batch(
    grid: tuple[int, int],
    acceleration: float,
    center_fraction: float,
    sigma: float,
    frames: int,
    seed: int,
    start: int = 0,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``[frames, *grid]`` k-t Gaussian variable-density masks (1 sampled; ``dtype`` float32 or the
    owner's bool) from the uniforms ``start + f N + i`` of the stream ``seed``, drawn and selected
    on ``device``. ``grid`` is ``(ky, kz)`` or, as the owner's ``grid_ndim=1``, ``(ky,)``."""
    dev, kind = placed(device, op="kt")
    if len(grid) not in (1, 2):
        raise ValueError(f"grid must be (ky,) or (ky, kz), got {tuple(grid)}")
    line = len(grid) == 1
    h, w = (grid[0], 1) if line else grid
    if kind == "cpu":
        host = np.empty((frames, h, w), np.float32)
        _masks.kt_mask_into(
            h, w, line, float(acceleration), float(center_fraction), float(sigma), seed, start, host
        )  # fmt: skip
        out = torch.from_numpy(host)
    else:
        out = torch.empty((frames, h, w), dtype=torch.float32, device=dev)
        _masks.gpu_kt_mask(
            *dispatch.frame(dev), seed, start, h, w,
            float(acceleration), float(center_fraction), float(sigma), frames, out.data_ptr(), line,
        )  # fmt: skip
    return out.reshape(frames, *grid).to(dtype)
