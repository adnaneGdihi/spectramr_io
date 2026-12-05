"""Write the resampling goldens the native kernels are tested against (``test_interp.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_interp_golden.py``.

Every output is the owner's own (SimpleITK 2.5 path) on a one-image subject:
``Resample`` (spacing targets), ``Affine`` (``default_pad_value="minimum"``) and
``ElasticDeformation`` from ``data/volumes/``. Each case ``i`` of ``interp_golden.npz`` stores
``{i}_kind`` (0 resample, 1 affine, 2 elastic), ``{i}_interp`` (0 nearest, 1 linear, 2 bspline),
``{i}_x`` ``(C, X, Y, Z)``, ``{i}_out``, the SimpleITK input and output grids as
``{i}_src``/``{i}_dst`` (18 floats: size, origin, spacing, direction row-major, LPS), and
``{i}_default``. Affine cases add ``{i}_affine`` (scales, LPS radians, LPS translation, LPS
centre) and ``{i}_points``/``{i}_mapped`` (SimpleITK's ``TransformPoint`` on sample points);
elastic cases add ``{i}_cp`` (control points) and ``{i}_fixed`` (the transform's fixed parameters).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk  # noqa: N813
import torch
from spectramr.data.volumes import (
    Affine,
    ElasticDeformation,
    LabelMap,
    Resample,
    ScalarImage,
    Subject,
)
from spectramr.data.volumes.sitk_bridge import image_center, nib_to_sitk

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261207)
CODE = {"nearest": 0, "linear": 1, "bspline": 2}


def _affine(spacing, origin, degrees_z=0.0):
    a = np.eye(4)
    c, s = np.cos(np.radians(degrees_z)), np.sin(np.radians(degrees_z))
    a[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag(spacing)
    a[:3, 3] = origin
    return a


def _grid(img: sitk.Image) -> np.ndarray:
    return np.asarray(
        [*img.GetSize(), *img.GetOrigin(), *img.GetSpacing(), *img.GetDirection()], np.float64
    )


def _image(x, affine, label):
    cls = LabelMap if label else ScalarImage
    return cls(tensor=torch.from_numpy(x.copy()), affine=affine)


def resample_case(x, affine, target, interp, label=False):
    sub = Subject(img=_image(x, affine, label))
    kw = {"label_interpolation": interp} if label else {"image_interpolation": interp}
    out = Resample(target, **kw)(sub)["img"].data.numpy()
    floating = nib_to_sitk(x[:1], affine, force_3d=True)
    spacing = Resample._parse_spacing(target)
    ref = Resample.get_reference_image(floating, spacing)
    return {
        "kind": 0,
        "interp": CODE[interp],
        "x": x,
        "out": out,
        "src": _grid(floating),
        "dst": _grid(ref),
        "default": 0.0,
    }


def affine_case(x, affine, scales, degrees, translation, interp, label=False):
    sub = Subject(img=_image(x, affine, label))
    kw = {"label_interpolation": interp} if label else {"image_interpolation": interp}
    op = Affine(scales, degrees, translation, **kw)
    out = op(sub)["img"].data.numpy()
    image = _image(x, affine, label)
    centre = np.asarray(image_center(image.spatial_shape, image.affine, lps=True))
    rad = np.radians(degrees) * np.array([-1, -1, 1])
    shift = np.asarray(translation, float) * np.array([-1, -1, 1])
    transform = op.get_affine_transform(image)
    grid = nib_to_sitk(x[:1], affine, force_3d=True)
    pts = RNG.uniform(-20, 20, (16, 3)) + centre
    mapped = np.asarray([transform.TransformPoint(tuple(p)) for p in pts])
    default = 0.0 if label else float(x[0].min())
    return {
        "kind": 1, "interp": CODE[interp], "x": x, "out": out, "src": _grid(grid), "dst": _grid(grid), "default": default,
        "affine": np.concatenate([scales, rad, shift, centre]), "points": pts, "mapped": mapped,
    }  # fmt: skip


def elastic_case(x, affine, cp, interp, label=False):
    sub = Subject(img=_image(x, affine, label))
    kw = {"label_interpolation": interp} if label else {"image_interpolation": interp}
    op = ElasticDeformation(control_points=cp, max_displacement=(2.0, 2.0, 2.0), **kw)
    out = op(sub)["img"].data.numpy()
    grid = nib_to_sitk(x[:1], affine, force_3d=True)
    fixed = np.asarray(op.get_bspline_transform(grid).GetFixedParameters())
    cp_used = cp.copy()
    if grid.GetSize()[2] == 1:
        cp_used[..., -1] = 0
    return {
        "kind": 2, "interp": CODE[interp], "x": x, "out": out, "src": _grid(grid), "dst": _grid(grid),
        "default": float(x[0].min()), "cp": cp_used, "fixed": fixed,
    }  # fmt: skip


def cases():
    f32 = (RNG.standard_normal((1, 13, 11, 7)) * 30 + 100).astype(np.float32)
    a1 = _affine((1.2, 0.9, 2.0), (3.0, -2.0, 5.0))
    lab = RNG.integers(-3, 9, (1, 13, 11, 7)).astype(np.int16)
    f64 = RNG.standard_normal((1, 10, 9, 8))
    oblique = _affine((1.0, 1.3, 1.6), (-4.0, 7.0, 1.0), degrees_z=20.0)
    flat = (RNG.standard_normal((1, 15, 12, 1)) * 5).astype(np.float32)
    two = RNG.random((2, 9, 8, 6)).astype(np.float32)
    for interp in ("nearest", "linear", "bspline"):
        yield resample_case(f32, a1, (0.8, 0.6, 1.3), interp)
        yield resample_case(f64, a1, 1.5, interp)
        yield resample_case(f32, oblique, 1.1, interp)
        yield resample_case(flat, a1, (0.7, 0.7, 1.0), interp)
    yield resample_case(lab, a1, (0.8, 0.6, 1.3), "nearest", label=True)
    yield resample_case(two, a1, (0.5, 0.7, 0.9), "linear")
    sc, dg, tr = (1.08, 0.93, 1.02), (4.0, -7.0, 12.0), (1.5, -0.5, 2.0)
    for interp in ("nearest", "linear", "bspline"):
        yield affine_case(f32, a1, sc, dg, tr, interp)
    yield affine_case(f32, oblique, sc, dg, tr, "linear")
    yield affine_case(lab, a1, sc, dg, tr, "nearest", label=True)
    vol = (RNG.standard_normal((1, 20, 18, 12)) * 20 + 60).astype(np.float32)
    cp = RNG.uniform(-2, 2, (7, 7, 4, 3))
    for interp in ("nearest", "linear", "bspline"):
        yield elastic_case(vol, a1, cp, interp)
    yield elastic_case(flat, a1, cp, "linear")
    yield elastic_case(lab, a1, cp, "nearest", label=True)


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    all_cases = list(cases())
    for i, case in enumerate(all_cases):
        payload |= {f"{i}_{k}": np.asarray(v) for k, v in case.items()}
    np.savez_compressed(HERE / "interp_golden.npz", **payload)
    print(f"wrote {len(all_cases)} cases, SimpleITK {sitk.Version.VersionString()}")


if __name__ == "__main__":
    main()
