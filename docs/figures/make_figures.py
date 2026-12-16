"""Render the documentation figures on a Shepp-Logan phantom: python docs/figures/make_figures.py.

Needs a build with the `parity` feature (masks), torch and matplotlib. Every panel runs in its
own guard: a failing one is listed at the end and the exit status is 1, so a figure is never
silently thinner than its caption says.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spectramr_io as sio
import torch

OUT = Path(__file__).parent
N = 256
SEED = 20261216
FAILED: list[str] = []

# (intensity, a, b, x0, y0, phi in degrees): the modified Shepp-Logan ellipses.
ELLIPSES = [
    (1.0, 0.69, 0.92, 0.0, 0.0, 0),
    (-0.8, 0.6624, 0.874, 0.0, -0.0184, 0),
    (-0.2, 0.11, 0.31, 0.22, 0.0, -18),
    (-0.2, 0.16, 0.41, -0.22, 0.0, 18),
    (0.1, 0.21, 0.25, 0.0, 0.35, 0),
    (0.1, 0.046, 0.046, 0.0, 0.1, 0),
    (0.1, 0.046, 0.046, 0.0, -0.1, 0),
    (0.1, 0.046, 0.023, -0.08, -0.605, 0),
    (0.1, 0.023, 0.023, 0.0, -0.606, 0),
    (0.1, 0.023, 0.046, 0.06, -0.605, 0),
]


def phantom(n: int = N) -> np.ndarray:
    y, x = np.mgrid[-1 : 1 : n * 1j, -1 : 1 : n * 1j]
    img = np.zeros((n, n), np.float32)
    for v, a, b, x0, y0, deg in ELLIPSES:
        t = np.deg2rad(deg)
        xr = (x - x0) * np.cos(t) + (y - y0) * np.sin(t)
        yr = -(x - x0) * np.sin(t) + (y - y0) * np.cos(t)
        img[(xr / a) ** 2 + (yr / b) ** 2 <= 1] += v
    return np.clip(img, 0, 1)


def fft2c(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x), norm="ortho"))


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k), norm="ortho"))


IMG = phantom()
KSP = fft2c(IMG).astype(np.complex64)


def logmag(k):
    return np.log1p(np.abs(k) * 20)


def show(ax, a, title="", vmax=None):
    ax.imshow(
        a,
        cmap="gray",
        vmin=0,
        vmax=vmax if vmax is not None else float(np.max(a)) or 1.0,
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def guarded(name: str, fn, ax=None):
    """Run one panel; on failure record it, mark the axes and go on."""
    try:
        return fn()
    except Exception as exc:
        FAILED.append(f"{name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        if ax is not None:
            ax.text(0.5, 0.5, f"{name}\nfailed", ha="center", va="center", fontsize=7, color="r")
            ax.set_xticks([])
            ax.set_yticks([])
        return None


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def line_mask(kind: str, r: float, index: int = 0) -> np.ndarray:
    line = np.zeros(N, np.uint8)
    sio.masks.line_mask_into(
        kind,
        {"center_fraction": 0.08, "density_power": 1.5, "acceleration": r},
        line,
        seed=SEED,
        index=index,
    )
    return np.repeat(line[:, None], N, axis=1).astype(np.float32)  # lines along the first axis


def fig_masks() -> None:
    kinds = ["variable_density", "random", "equispaced"]
    rates = [2.0, 4.0, 8.0]
    fig, axes = plt.subplots(len(kinds), 3 * len(rates), figsize=(15, 5.4))
    fig.suptitle("Cartesian line masks: mask, masked k-space, zero-filled image", fontsize=10)
    for i, kind in enumerate(kinds):
        for j, r in enumerate(rates):
            cols = axes[i, 3 * j : 3 * j + 3]
            m = guarded(f"mask {kind} R={r:g}", lambda kind=kind, r=r: line_mask(kind, r), cols[0])
            if m is None:
                continue
            kk = KSP * m
            show(cols[0], m, f"{kind} R={r:g}", 1.0)
            show(cols[1], logmag(kk), "masked |k|")
            show(cols[2], np.abs(ifft2c(kk)), "zero-filled", 1.0)
    fig.tight_layout()
    save(fig, "masks.png")


def degrade(source: str, axis: str, x: np.ndarray, theta: float, **kw) -> np.ndarray:
    out = np.empty_like(x)
    if axis in {"gaussian_noise", "rician_noise", "contrast"}:
        kw.setdefault("pool", "call")
    sio.degrade_into(source, axis, x, out, theta, SEED, **kw)
    return out


def fig_degradations_image() -> None:
    axes_names = ["gaussian_noise", "rician_noise", "bias_field", "gamma", "contrast"]
    thetas = [0.2, 0.5, 0.8]
    x = IMG[None, None].copy()
    fig, axes = plt.subplots(len(axes_names), 1 + len(thetas), figsize=(7, 1.9 * len(axes_names)))
    fig.suptitle("Image-domain degradations: severity theta from the left", fontsize=10)
    for i, name in enumerate(axes_names):
        show(axes[i, 0], IMG, f"{name}\nclean", 1.0)
        for j, th in enumerate(thetas, start=1):
            out = guarded(
                f"{name} theta={th}",
                lambda name=name, th=th: degrade("core_library", name, x, th),
                axes[i, j],
            )
            if out is not None:
                show(axes[i, j], out[0, 0], f"theta={th}", 1.0)
    fig.tight_layout()
    save(fig, "degradations_image.png")


def fig_degradations_kspace() -> None:
    names = [
        "nyquist_ghost",
        "partial_fourier",
        "cartesian_undersamp",
        "spike",
        "complex_gaussian",
        "receiver_gain_drift",
        "adc_clipping",
        "adc_quantization",
    ]
    thetas = [0.3, 0.8]
    k = KSP[None, None].copy()
    fig, axes = plt.subplots(len(names), 1 + 2 * len(thetas), figsize=(9, 1.9 * len(names)))
    fig.suptitle(
        "k-space degradations (physics registry): corrupted k-space and the image it gives",
        fontsize=10,
    )
    for i, name in enumerate(names):
        show(axes[i, 0], IMG, f"{name}\nclean", 1.0)
        for j, th in enumerate(thetas):
            out = guarded(
                f"{name} theta={th}",
                lambda name=name, th=th: degrade("physics_registry", name, k, th),
                axes[i, 1 + 2 * j],
            )
            if out is not None:
                show(axes[i, 1 + 2 * j], logmag(out[0, 0]), f"|k| theta={th}")
                show(axes[i, 2 + 2 * j], np.abs(ifft2c(out[0, 0])), "image", 1.0)
    fig.tight_layout()
    save(fig, "degradations_kspace.png")


def fig_windows() -> None:
    x = torch.from_numpy(IMG)[None, None].contiguous()
    roi, overlap = (96, 96), 0.5
    plan = guarded("window plan", lambda: sio.window.plan((N, N), roi, overlap))
    patches = guarded("window extract", lambda: sio.window.extract(x, roi, overlap))
    weight = guarded("window weight", lambda: sio.window.weight(roi, "gaussian"))
    if plan is None or patches is None or weight is None:
        return
    n = min(int(plan["windows"]), 8)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    fig.suptitle(
        f"Sliding windows {roi[0]}x{roi[1]}, overlap {overlap}: {plan['windows']} windows, Gaussian weight",
        fontsize=10,
    )
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].axis("on")
    show(axes[0, 0], IMG, "image", 1.0)
    axes[1, 0].axis("on")
    show(axes[1, 0], weight.numpy(), "Gaussian weight", float(weight.max()))
    for k in range(n):
        ax = axes.flat[1 + k] if k < 4 else axes.flat[2 + k]
        ax.axis("on")
        show(ax, patches[k, 0].numpy(), f"window {k}", 1.0)
    fig.tight_layout()
    save(fig, "windows.png")


def fig_resample() -> None:
    x = torch.from_numpy(IMG)[None, None].contiguous()
    modes = ["nearest", "bilinear", "bicubic", "area"]
    size = (48, 48)
    fig, axes = plt.subplots(1, 1 + len(modes), figsize=(11, 2.8))
    fig.suptitle(f"Resampling to {size[0]}x{size[1]} (displayed at the same scale)", fontsize=10)
    show(axes[0], IMG, f"{N}x{N} original", 1.0)
    for ax, mode in zip(axes[1:], modes, strict=True):
        out = guarded(
            f"resample {mode}",
            lambda mode=mode: sio.resample_interpolate(x, size=size, mode=mode),
            ax,
        )
        if out is not None:
            show(ax, out[0, 0].numpy(), mode, 1.0)
    fig.tight_layout()
    save(fig, "resample.png")


def fig_overview() -> None:
    """The mosaic: one phantom through masking, degradation and resampling, side by side."""
    cells: list[tuple[str, np.ndarray | None, float | None]] = [("phantom", IMG, 1.0)]
    m = guarded("overview mask", lambda: line_mask("variable_density", 4.0))
    if m is not None:
        cells += [("variable-density R=4", m, 1.0), ("zero-filled", np.abs(ifft2c(KSP * m)), 1.0)]
    x = IMG[None, None].copy()
    k = KSP[None, None].copy()
    for label, src, name, th, base in [
        ("Rician noise", "core_library", "rician_noise", 0.6, x),
        ("bias field", "core_library", "bias_field", 0.6, x),
        ("gamma", "core_library", "gamma", 0.6, x),
        ("Nyquist ghost", "physics_registry", "nyquist_ghost", 0.6, k),
        ("spikes", "physics_registry", "spike", 0.6, k),
        ("ADC clipping", "physics_registry", "adc_clipping", 0.6, k),
    ]:
        out = guarded(
            f"overview {label}",
            lambda src=src, name=name, th=th, base=base: degrade(src, name, base, th),
        )
        if out is not None:
            img = np.abs(ifft2c(out[0, 0])) if np.iscomplexobj(out) else out[0, 0]
            cells.append((label, img, 1.0))
    r = guarded(
        "overview resample",
        lambda: sio.resample_interpolate(
            torch.from_numpy(IMG)[None, None], size=(64, 64), mode="area"
        ),
    )
    if r is not None:
        cells.append(("area 64x64", r[0, 0].numpy(), 1.0))
    cols = 4
    rows = -(-len(cells) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.7 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (t, a, vm) in zip(np.atleast_1d(axes).flat, cells, strict=False):
        ax.axis("on")
        show(ax, a, t, vm)
    fig.suptitle("spectramr_io on a Shepp-Logan phantom", fontsize=11)
    fig.tight_layout()
    save(fig, "overview.png")


if __name__ == "__main__":
    for f in (
        fig_overview,
        fig_masks,
        fig_degradations_image,
        fig_degradations_kspace,
        fig_windows,
        fig_resample,
    ):
        guarded(f.__name__, f)
    if FAILED:
        print("\nFAILED PANELS:\n  " + "\n  ".join(FAILED))
        sys.exit(1)
