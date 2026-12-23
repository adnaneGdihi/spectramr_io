"""Problems of the solver tests: real M4Raw slices under ``$SPECTRAMR_DATABASES`` (nothing from them is
stored here), synthetic ones otherwise."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from _data_roots import DB
from spectramr_io import solvers

M4RAW = Path(DB) / "m4raw"
VAL = M4RAW / "data_slicechunked/multicoil_val/multicoil_val"


def per_image():
    """The SENSE methods that solve each image alone; coupled and k-space methods have own tests."""
    rows = {n: solvers.solver_meta(n) for n in solvers.list_solvers()}
    return [n for n, m in rows.items() if not m["coupled"] and m["operator"] == "sense_cartesian"]


def line_mask(w, accel, centre, seed=0):
    """A random line mask ``(1, w)``: ``centre`` full lines and one in ``accel`` overall."""
    g = np.random.default_rng(seed)
    m = np.zeros(w, np.float32)
    at = w // 2 - centre // 2
    m[at : at + centre] = 1
    rest = np.flatnonzero(m == 0)
    m[g.choice(rest, max(w // accel - centre, 0), replace=False)] = 1
    return torch.from_numpy(m)[None]


def m4raw(slices=(8,), subject="2022061203", contrast="T1"):
    """``(kspace, maps)`` complex64 ``(S, 4, 256, 256)`` of a validation subject."""
    if not VAL.is_dir():
        pytest.skip("needs M4Raw under $SPECTRAMR_DATABASES")
    h5py = pytest.importorskip("h5py")
    with h5py.File(VAL / f"{subject}_{contrast}01.h5", "r") as f:
        k = np.stack([f["kspace"][s] for s in slices])
    maps = torch.load(M4RAW / f"coil_maps/{subject}_{contrast}.pt", weights_only=True)["maps"]
    return torch.from_numpy(k), maps[list(slices)].contiguous()


def synthetic(items=2, coils=4, h=64, w=48, seed=0):
    """A smooth-map problem: ``(kspace, maps)`` of random blobs."""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    angle = 2 * torch.pi * torch.arange(coils) / coils
    near = (y - angle.sin()[:, None, None]) ** 2 + (x - angle.cos()[:, None, None]) ** 2
    maps = torch.polar(torch.exp(-near), x * angle[:, None, None] + y)
    maps = (maps / maps.abs().square().sum(0).sqrt().max()).to(torch.complex64)
    maps = maps.expand(items, coils, h, w).contiguous()
    c = torch.rand((items, 5, 2), generator=g) - 0.5
    d = (y - c[..., 0, None, None]) ** 2 + (x - c[..., 1, None, None]) ** 2
    img = torch.where(d < 0.06, 1.0, 0.0).sum(1) * torch.polar(torch.ones(h, w), y - x)
    return fft2c(maps * img[:, None]), maps


def fft2c(x, inverse=False):
    """The centred orthonormal DFT, in torch."""
    f = torch.fft.ifft2 if inverse else torch.fft.fft2
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    return torch.fft.fftshift(f(x, norm="ortho"), dim=(-2, -1)).to(torch.complex64)


def rel(a, b):
    """``||a - b|| / ||b||`` in float64."""
    a, b = (t.to(torch.complex128).flatten() for t in (a, b))
    return float((a - b).norm() / b.norm())


def peak(a, b):
    """``max |a - b| / max |b|``."""
    return float((a - b).abs().max() / b.abs().max())


# The options a row has no default for, one table for every test that runs all rows.
REQUIRED = {
    **dict.fromkeys(("l1_image", "l1_wavelet", "l1_image_nufft", "l1_wavelet_nufft"), "lam"),
    "cg_sense_b0": "segments",
}


def required_options(name):
    option = {"lam": 0.005, "segments": 8}
    return {REQUIRED[name]: option[REQUIRED[name]]} if name in REQUIRED else {}


def sense_methods(solvers):
    """The methods that reconstruct k-space one image at a time, which the generic tests run."""
    return [
        n
        for n in solvers.list_solvers()
        if solvers.solver_meta(n)["input_domain"] == "kspace"
        and not solvers.solver_meta(n)["coupled"]
    ]


def call_of(solvers, name, k, mask, maps, **kw):
    """``(data, kwargs)`` of ``name`` for one Cartesian problem ``k (..., C, H, W)``, from what its
    row needs and refuses. A row that estimates its maps gets none. Off the grid the samples are
    those of the full grid, with the mask as their weights."""
    meta = solvers.solver_meta(name)
    if "maps" in meta["required"] or "maps" in meta["optional"]:
        kw["maps"] = maps
    if meta["trajectory"] != "non_cartesian":
        return k, {"mask": mask, **kw}
    h, w = k.shape[-2:]
    radians = [2 * torch.pi * (torch.arange(n) - n // 2) / n for n in (h, w)]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    arrays = {
        "trajectory": torch.stack(torch.meshgrid(*radians, indexing="ij")).flatten(1).float(),
        "field_map": 30 * torch.sin(y + 2 * x),
        "sample_times": torch.linspace(0, 0.02, h * w),
    }
    kw["arrays"] = {a: arrays[a] for a in meta["arrays"]}
    kw["weights"] = mask.expand(*mask.shape[:-2], h, w).flatten(-2).contiguous()
    if "density" in meta["parameters"]:
        kw["density"] = "given"
    return k.flatten(-2).contiguous(), kw


def on_cuda(kw):
    """``kwargs`` with every tensor on the device."""
    return {
        key: on_cuda(v) if isinstance(v, dict) else v.cuda() if torch.is_tensor(v) else v
        for key, v in kw.items()
    }


def bart_run(*args, **kw):
    root = os.environ.get("BART_TOOLBOX_PATH")
    if not root:
        pytest.skip("BART_TOOLBOX_PATH not set")
    sys.path.append(f"{root}/python")
    from bart import bart

    out = bart(*args, **kw)
    assert bart.ERR == 0, bart.stderr
    return out
