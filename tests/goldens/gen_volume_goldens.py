"""Write the goldens for the native volume kernels (``test_volume_ops.py``, ``test_sample.py``).

Source tree: the owners are read from the integration branch at acf1e1b89f, because this branch
(``feat/native-plane``) does not carry ``data/precision.py`` or ``data/collation/device_lift.py``,
and its ``data/volumes`` files equal integ's apart from ``chained(...)`` wrappers that change
no values. Run from that tree's root::

    PYTHONPATH=src python <plane>/native/tests/goldens/gen_volume_goldens.py

Every expected array comes from the owner itself: ``patching.pad_image`` / ``crop_image``,
``Flip``, ``CropOrPad`` (+ its random placement under a seed), ``Image`` geometry,
``types`` complex layouts, ``encodings._to_channels_first`` and ``transforms.layout``.
Files: ``volume_pad.npz``, ``volume_ops.npz`` and ``volume_geometry.npz``, each under the 500 KB
hook limit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.data.transforms.layout import canonical_to_tio, tio_to_canonical
from spectramr.data.volumes.crop_or_pad import CropOrPad
from spectramr.data.volumes.encodings import _to_channels_first
from spectramr.data.volumes.flip import Flip
from spectramr.data.volumes.image import ScalarImage
from spectramr.data.volumes.patching import crop_image, pad_image
from spectramr.data.volumes.subject import Subject
from spectramr.data.volumes.types import channel_stacked_to_complex, complex_to_channel_stacked

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261204)
OUT: dict[str, np.ndarray] = {}
PAD: dict[str, np.ndarray] = {}


def _affine() -> np.ndarray:
    q, _ = np.linalg.qr(RNG.standard_normal((3, 3)))
    a = np.eye(4)
    a[:3, :3] = q * RNG.uniform(0.3, 3.0, 3)
    a[:3, 3] = RNG.uniform(-120, 120, 3)
    return a


def _volume(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    if dtype.startswith("complex"):
        return (RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)).astype(dtype)
    if dtype.startswith("float"):
        x = RNG.standard_normal(shape) * 10.0
        x.flat[0] = np.nan if dtype != "float16" else x.flat[0]
        return x.astype(dtype)
    info = np.iinfo(dtype)
    return RNG.integers(info.min, info.max, shape, endpoint=True).astype(dtype)


def _put(kind: str, i: int, **arrays: object) -> None:
    for k, v in arrays.items():
        (PAD if kind == "pad" else OUT)[f"{kind}/{i}/{k}"] = np.asarray(v)


def pads() -> None:
    """One group per (shape, dtype): the input, its affine, and per width every mode's output."""
    widths = [(1, 2, 0, 0, 3, 1), (0, 0, 9, 7, 0, 0), (4, 0, 1, 1, 2, 5), (0, 1, 0, 0, 0, 0)]
    modes: list[object] = [0.0, -1.75, 2.5, "constant", "edge", "reflect", "symmetric", "wrap"]
    g = 0
    for shape in [(2, 3, 2, 1), (1, 1, 2, 3), (1, 4, 1, 2)]:
        for dtype in ["float32", "float64", "float16", "int16", "uint8", "int32", "complex64"]:
            ms = modes + ([] if dtype == "complex64" else ["maximum", "minimum"])
            x = _volume(shape, dtype)
            img = ScalarImage(tensor=x.copy(), affine=_affine())
            outs, affines = [], []
            for w in widths:
                results = [pad_image(img, w, m) for m in ms]
                outs.append(np.stack([r[0].numpy() for r in results]))
                affines.append(results[0][1])
            _put("pad", g, x=x, affine=img.affine, widths=widths, modes=[str(m) for m in ms],
                 numeric=[isinstance(m, float) for m in ms], affine_out=np.stack(affines),
                 **{f"out{k}": o for k, o in enumerate(outs)})  # fmt: skip
            g += 1


def crops() -> None:
    for i, (shape, ini, fin) in enumerate(
        [((2, 6, 5, 4), (1, 0, 2), (5, 5, 3)), ((1, 9, 1, 7), (3, 0, 0), (9, 1, 7))]
    ):
        x = _volume(shape, "float32")
        img = ScalarImage(tensor=x.copy(), affine=_affine())
        c = crop_image(img, list(ini), list(fin))
        _put("crop", i, x=x, out=c.data.numpy(), ini=ini, fin=fin, affine=img.affine,
             affine_out=c.affine)  # fmt: skip


def flips() -> None:
    for i, axes in enumerate([(0,), (2,), (0, 1), (0, 1, 2), (1, 2)]):
        x = _volume((2, 5, 4, 3), "int16")
        s = Subject(t=ScalarImage(tensor=x.copy()))
        _put("flip", i, x=x, out=Flip(axes)(s)["t"].data.numpy(), axes=axes)


def crop_or_pads() -> None:
    cases = [
        ((7, 4, 3), (4, 9, 3), "reflect", {}),
        ((5, 8, 1), (8, 5, 1), 0.0, {}),
        ((6, 6, 6), (3, 9, 6), "edge", {"only_crop": True}),
        ((6, 6, 6), (3, 9, 6), "edge", {"only_pad": True}),
        ((9, 2, 5), (4, 4, 4), "reflect", {}),
        ((1, 3, 2), (4, 1, 5), "reflect", {}),
    ]
    for i, (spatial, target, mode, kw) in enumerate(cases):
        x = _volume((2, *spatial), "float32")
        img = ScalarImage(tensor=x.copy(), affine=_affine())
        t = CropOrPad(target, padding_mode=mode, **kw)
        pad, crop = t._compute_center_crop_or_pad(Subject(t=img), target)
        out = t(Subject(t=img))["t"]
        _put("cop", i, x=x, out=out.data.numpy(), target=target, mode=str(mode),
             numeric=isinstance(mode, float), only_crop=kw.get("only_crop", False),
             only_pad=kw.get("only_pad", False), padding=pad or (), cropping=crop or (),
             affine=img.affine, affine_out=out.affine)  # fmt: skip
    # Record the placement the call itself draws (the transform consumes the generator first).
    draw = CropOrPad._get_random_six_bounds_parameters
    drawn: list[tuple] = []
    CropOrPad._get_random_six_bounds_parameters = staticmethod(
        lambda p: drawn.append(draw(p)) or drawn[-1]
    )
    for i, seed in enumerate([3, 11, 29]):
        x = _volume((1, 11, 6, 9), "float32")
        torch.manual_seed(seed)
        out = CropOrPad((5, 4, 9), location="random")(Subject(t=ScalarImage(tensor=x.copy())))
        _put("cop_random", i, x=x, out=out["t"].data.numpy(), cropping=drawn[-1])
    CropOrPad._get_random_six_bounds_parameters = staticmethod(draw)


def permutes_and_stacks() -> None:
    perms = [(0, 1, 2, 3), (3, 0, 1, 2), (3, 0, 2, 1), (1, 0, 3, 2), (2, 3, 1, 0)]
    for i, (shape, perm, dtype) in enumerate(
        [((2, 3, 4, 5), p, d) for p in perms for d in ("float32", "complex128", "uint8")]
    ):
        x = _volume(shape, dtype)
        _put("perm", i, x=x, out=torch.from_numpy(x).permute(perm).contiguous().numpy(), perm=perm)
    for i, (n, shape, dtype) in enumerate([(5, (4, 6, 7), "complex64"), (3, (2, 3), "float16")]):
        xs = [_volume(shape, dtype) for _ in range(n)]
        _put(
            "stack", i, xs=np.stack(xs), out=torch.stack([torch.from_numpy(v) for v in xs]).numpy()
        )


def layouts() -> None:
    for i, (shape, pe) in enumerate(
        [((2, 5, 4, 3), "W"), ((2, 5, 4, 3), "H"), ((3, 6, 2, 1), "H")]
    ):
        x = _volume(shape, "complex64")
        canon = tio_to_canonical(torch.from_numpy(x), pe)[0].transpose(0, 1).contiguous()
        back = canonical_to_tio(canon.transpose(0, 1).unsqueeze(0), pe).contiguous()
        _put("layout", i, x=x, canon=canon.numpy(), back=back.numpy(), pe=pe)
    for i, (shape, dim) in enumerate([((2, 3, 4, 5), -3), ((3, 4, 5), -3), ((2, 3, 4, 5, 6), 1)]):
        z = _volume(shape, "complex64")
        st = complex_to_channel_stacked(torch.from_numpy(z), dim)
        _put("stacked", i, z=z, stacked=st.numpy(), dim=dim)
        if dim == -3:
            _put("unstacked", i, x=st.numpy(), z=channel_stacked_to_complex(st).numpy())
    for i, shape in enumerate([(4, 5), (4, 5, 6), (4, 5, 6, 3), (4, 5, 6, 1, 2)]):
        x = _volume(shape, "int16")
        _put("chfirst", i, x=x, out=np.ascontiguousarray(_to_channels_first(x)))


def geometry() -> dict[str, np.ndarray]:
    g: dict[str, np.ndarray] = {}
    affines = [np.eye(4), np.diag([-2.0, 1.5, 3.0, 1.0])]
    perm = np.eye(4)[[1, 2, 0, 3]] * np.array([0.5, -1, 2, 1])[:, None]
    zero = np.diag([1.0, 2.0, 0.0, 1.0])
    shear = np.eye(4)
    shear[0, 1] = 0.4
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    rot45 = np.eye(4)
    rot45[:2, :2] = [[c, -s], [s, c]]
    affines += [perm, zero, shear, rot45] + [_affine() for _ in range(40)]
    for i, a in enumerate(affines):
        img = ScalarImage(tensor=np.zeros((1, 2, 3, 4), np.float32), affine=a)
        g[f"{i}/affine"] = img.affine
        g[f"{i}/spacing"] = np.array(img.spacing)
        g[f"{i}/origin"] = np.array(img.origin)
        g[f"{i}/orientation"] = np.array(["-" if c is None else c for c in img.orientation])
    for i, dtype in enumerate(["uint16", "uint8", "int16", "float16", "complex64"]):
        x = _volume((2, 3, 4, 1), dtype)
        img = ScalarImage(tensor=x.copy())
        g[f"ctor/{i}/x"] = x
        g[f"ctor/{i}/held"] = np.array(str(img.data.dtype).removeprefix("torch."))
        g[f"ctor/{i}/memory"] = np.array(img.memory)
        g[f"ctor/{i}/is_2d"] = np.array(img.is_2d())
    return g


if __name__ == "__main__":
    pads()
    crops()
    flips()
    crop_or_pads()
    permutes_and_stacks()
    layouts()
    np.savez_compressed(HERE / "volume_pad.npz", **PAD)
    np.savez_compressed(HERE / "volume_ops.npz", **OUT)
    np.savez_compressed(HERE / "volume_geometry.npz", **geometry())
    for name in ("volume_pad.npz", "volume_ops.npz", "volume_geometry.npz"):
        size = (HERE / name).stat().st_size
        assert size < 500_000, f"{name} is {size} bytes"
        print(name, size)
