"""Problems of the solver tests: real M4Raw slices under ``$SPECTRAMR_DATABASES`` (nothing from them is
stored here), synthetic ones otherwise."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from _data_roots import DB
from _field_problems import complex_of, spheres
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


def along_readout(x, f):
    """The centred orthonormal DFT ``f`` (``np.fft.fft`` or ``ifft``) of the last axis."""
    return np.fft.fftshift(f(np.fft.ifftshift(x, axes=-1), norm="ortho"), axes=-1)


def epi_ghost(k, offset, slope, lines=3, polarity=None, segment=None):
    """``(ghosted, reference)`` in complex128 of clean k-space ``(..., C, H, W)``: a line of
    negative polarity is turned by ``exp(i (a + b x))`` in the hybrid space, with ``(a, b)`` per
    segment and coil ``(S, C)``. The reference repeats the line ``H // 2``."""
    h, w = k.shape[-2:]
    offset, slope = np.atleast_2d(offset), np.atleast_2d(slope)
    phi = offset[..., None] + slope[..., None] * (np.arange(w) - w // 2)
    segments, coils = phi.shape[:2]
    pol = np.where(np.arange(h) % 2, -1.0, 1.0) if polarity is None else np.asarray(polarity)
    seg = np.zeros(h, int) if segment is None else np.asarray(segment, int)
    turn = np.exp(1j * (pol < 0)[None, :, None] * phi[seg].transpose(1, 0, 2))
    hybrid = along_readout(np.asarray(k, np.complex128), np.fft.ifft)
    ghosted = along_readout(hybrid * turn, np.fft.fft)
    clean = hybrid[..., h // 2 : h // 2 + 1, :]
    ref_pol = np.where(np.arange(lines) % 2, -1.0, 1.0)
    reference = clean[..., None, :, :, :] * np.exp(
        1j * (ref_pol < 0)[None, None, :, None] * phi[:, :, None, :]
    )
    reference = along_readout(reference, np.fft.fft).reshape(
        *k.shape[:-3], segments, coils, lines, w
    )
    return ghosted, reference


def columns(w, r, acs, h=None, offset=0):
    """Every ``r``-th column and ``acs`` columns from ``w // 2 - acs // 2``."""
    m = torch.zeros(h or w, w)
    m[:, offset::r] = 1
    m[:, w // 2 - acs // 2 : w // 2 - acs // 2 + acs] = 1
    return m


def rss(k):
    """The root-sum-of-squares image of coil k-space ``(..., C, h, w)``."""
    return fft2c(k, inverse=True).abs().square().sum(-3).sqrt()


def rel(a, b):
    """``||a - b|| / ||b||`` in float64."""
    a, b = (t.cpu().to(torch.complex128).flatten() for t in (a, b))
    return float((a - b).norm() / b.norm())


def peak(a, b):
    """``max |a - b| / max |b|``."""
    return float((a - b).abs().max() / b.abs().max())


def flips_within(device, host, nudged):
    """Whether the iteration counts of ``device`` leave ``host``'s in at most three times the voxels
    that a one-ulp nudge of the input moves on the host."""
    return int((device != host).sum()) <= 3 * int((nudged != host).sum())


def required_options(name):
    """A value for each option the row has no default for, as its ``solver_meta`` lists them."""
    values = {
        "lam": 0.005,
        "lam_low_rank": 0.05,
        "lam_sparse": 0.02,
        "pe_axis": "w",
        "segments": 8,
        "venc": 0.15,
    }
    values |= {"lam_difference": 0.005, "delta_te": 2.3, "gamma": 1e-4, "shots": 2, "seed": 0}
    values |= {"voxel_z": 2.0, "voxel_y": 1.0, "voxel_x": 1.0}
    values |= {"beta": 0.01, "mu": 0.02, "lam_motion": 0.005, "smooth_phase": True}
    params = solvers.solver_meta(name)["parameters"]
    return {key: values[key] for key, spec in params.items() if spec.get("required")}


def any_call(name):
    """``(kspace, keywords)`` of a small problem any iterative row takes, from its ``solver_meta``:
    frames for a coupled row, a partial-Fourier line mask for that operator."""
    m = solvers.solver_meta(name)
    if m["family"] == "field":  # a map, not k-space
        chi, mask = spheres((16, 32, 24))
        inside = mask.flatten(1).any(1)  # a per-slice method takes no slice without a sample
        chi, mask = chi[inside], mask[inside]
        if name == "b0_tikhonov":  # one plane, one item
            chi, mask = chi[len(chi) // 2], mask[len(mask) // 2]
        return complex_of(chi), required_options(name) | {"mask": mask}
    if name == "grappa_gfactor":
        k, maps = synthetic(items=1, coils=4, h=32, w=48)
        g = torch.Generator().manual_seed(1)
        k = k + 0.02 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
        mask = columns(48, 2, 12, 32)
        half = torch.randn(4, 4, dtype=torch.complex64, generator=g) / 4
        psi = (half @ half.mH + torch.eye(4)).contiguous()
        kw = {"mask": mask, "maps": maps[:1], "arrays": {"noise_covariance": psi}}
        return (k * mask).contiguous(), kw
    if name == "ideal_smooth":  # Water and fat side by side in a field that rises.
        te, x = torch.tensor([1.2, 2.2, 3.4, 4.0]), torch.arange(24) + 0.0
        fat = torch.where(x < 12, 0.2, 0.7) * torch.exp(-0.4j * 2 * torch.pi * te[:, None])
        y = (torch.where(x < 12, 0.8, 0.3) + fat) * torch.exp(0.02j * te[:, None] * x)
        y = y[:, None].expand(4, 32, 24).to(torch.complex64).contiguous()
        arrays = {"te": te, "fat_frequency": torch.tensor([-400.0])}
        arrays["fat_amplitude"] = torch.ones(1)
        return y, {"arrays": arrays, "noise_sigma": 0.01}
    frames = 4 if m["coupled"] else 1
    k, maps = synthetic(items=frames, coils=4, h=32, w=24)
    if "reference" in m["arrays"]:  # EPI ghost correction
        ghosted, reference = epi_ghost(k.numpy(), np.full(4, 0.4), np.full(4, 0.05))
        # Without noise the residual is rounding alone and moves by half under a 6e-8 change of
        # the reference, so no device could be held to it.
        noise = np.random.default_rng(5).standard_normal((2, *reference.shape))
        reference = reference + 0.02 * np.abs(reference).max() * (noise[0] + 1j * noise[1])
        arrays = {"reference": torch.from_numpy(reference.astype(np.complex64))}
        return torch.from_numpy(ghosted.astype(np.complex64)), {"arrays": arrays}
    if name == "dlmri":  # in patches without signal or noise, rounding alone picks the atoms
        g = torch.Generator().manual_seed(1)
        k = k + 0.02 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    kw = required_options(name)
    if m["draws"]:
        kw["seed"] = 0
    if m["operator"] == "partial_fourier":
        lines = (torch.arange(24) >= 8).float()
    else:  # ac_loraks calibrates on the columns sampled together with their mirrors
        lines = line_mask(24, 2, 18 if name == "ac_loraks" else 6).reshape(24)
    mask = lines.expand(frames, 32, 24).contiguous()
    if m["trajectory"] == "non_cartesian":
        axes = (2, frames // 2) if len(m["coupled"]) == 2 else (frames,)
        return call_of(solvers, name, k.unflatten(0, axes), mask.unflatten(0, axes), maps[:1], **kw)
    kw["mask"] = mask
    if "probability" in m["arrays"]:  # one coil, sampled at points
        kw["arrays"] = {"probability": torch.full((32, 24), 0.5)}
        return k[:, :1].contiguous(), kw
    if "maps" in m["required"]:
        kw["maps"] = maps[:1]
    if name == "smash":  # the member that iterates
        kw |= {"maps": maps[:1], "calibration": "generalized"}
    arrays = [key for key, spec in m["arrays"].items() if spec["required"]]
    if arrays == ["shot"]:
        kw["arrays"] = {"shot": (torch.arange(32) % 2).float()}
        kw["mask"] = mask = torch.ones(frames, 32, 24)
    elif arrays == ["dictionary", "table"]:
        g = torch.Generator().manual_seed(1)
        atoms = torch.randn(32, frames, dtype=torch.complex64, generator=g)
        kw["arrays"] = {"dictionary": atoms, "table": torch.arange(32.0).reshape(32, 1)}
    elif arrays == ["shifts"]:  # two slices, one shifted by no whole number of samples
        kw |= {"maps": torch.cat([maps[:1], maps[:1].flip(-1)]).contiguous(), "map_sets": True}
        kw["arrays"] = {"shifts": torch.tensor([0.0, 0.3])}
    elif arrays == ["ti"]:
        kw["arrays"] = {"ti": torch.linspace(50, 2000, frames)}
    elif arrays:
        g = torch.Generator().manual_seed(1)
        drawn = torch.randn(frames, 2, dtype=torch.complex64, generator=g)
        known = {
            "basis": torch.linalg.qr(drawn)[0].contiguous(),
            "training": torch.randn(frames, 32, 24, dtype=torch.complex64, generator=g),
            "laplacian": solvers.graph_laplacian(torch.randn(frames, 5, generator=g)),
        }
        assert set(arrays) <= set(known), f"{name}: teach any_call its arrays {arrays}"
        kw["arrays"] = {a: known[a] for a in arrays}
    return k, kw


#: The calibrated k-space methods: they read no maps and return coil k-space.
CALIBRATED = ["grappa", "spirit"]


def sense_methods(solvers):
    """Every method that reconstructs an image from k-space, one image at a time: :func:`per_image`,
    the rows off the grid and ``nlinv``. A row of uniform lattices only refuses their masks and is
    held by its own file, and so is one of a single coil and a sampling density."""
    rows = {n: solvers.solver_meta(n) for n in solvers.list_solvers()}
    return [
        n
        for n, m in rows.items()
        if not m["coupled"]
        and m["sampling"] != "uniform"
        and "probability" not in m["arrays"]
        and m["input_domain"] == "kspace"
        and m["task"] == "reconstruction"
        and m["output_domain"] in ("image", "image_and_coils")
    ]


def call_of(solvers, name, k, mask, maps, **kw):
    """``(data, kwargs)`` of ``name`` for one Cartesian problem ``k (..., C, H, W)``, from what its
    row needs and refuses. A row that estimates its maps gets none. Off the grid the samples are
    those of the full grid, with the mask as their weights."""
    meta = solvers.solver_meta(name)
    if "maps" in meta["required"] or "maps" in meta["optional"]:
        kw["maps"] = maps
    if "shifts" in meta["arrays"]:  # one slice, where it is
        kw["arrays"] = {"shifts": torch.zeros(1)}
    if meta["trajectory"] != "non_cartesian":
        if "shot" in meta["arrays"]:  # interleaved rows
            kw["arrays"] = {"shot": (torch.arange(k.shape[-2]) % 2).float()}
        return k, {"mask": mask, **kw}
    h, w = k.shape[-2:]
    radians = [2 * torch.pi * (torch.arange(n) - n // 2) / n for n in (h, w)]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    arrays = {
        "trajectory": torch.stack(torch.meshgrid(*radians, indexing="ij")).flatten(1).float(),
        # The rows that leave the field out of the adjoint take a fifth of a cycle at most.
        "field_map": (10 if name.endswith("_sense_b0") and name != "cg_sense_b0" else 30)
        * torch.sin(y + 2 * x),
        "sample_times": torch.linspace(0, 0.02, h * w),
    }
    if "laplacian" in meta["arrays"]:
        arrays["laplacian"] = solvers.graph_laplacian(k.abs().flatten(-3)[:, ::97])
    kw["arrays"] = {a: arrays[a] for a in meta["arrays"]}
    if meta["coupled"]:  # a trajectory of its own for every frame
        frames = k.shape[-3 - len(meta["coupled"]) : -3]
        kw["arrays"]["trajectory"] = arrays["trajectory"].expand(*frames, -1, -1).contiguous()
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
