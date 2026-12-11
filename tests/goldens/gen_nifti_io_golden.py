"""Freeze nibabel output for ``test_nifti_bytes.py`` and ``test_nifti_pair.py``.

Run: ``source gan_mri/.venv/bin/activate; python tests/goldens/gen_nifti_io_golden.py``.

- ``io_nifti_bytes.npz``: ``Nifti1Image.to_bytes()`` images (file ``x.nii``) and what
  ``from_bytes`` reads back: ``data`` (``np.asarray(img.dataobj)``, native byte order), ``affine``
  and ``zooms``.
- ``io_nifti_pair.npz``: ``Nifti1Pair`` saved to ``x.hdr`` and ``x.img``, with the ``array`` and
  ``affine`` that produced it and ``meta`` (JSON: recipe, vector).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _golden import save  # noqa: E402

RNG = np.random.default_rng(20261211)
VERSIONS = f"nibabel={nib.__version__} numpy={np.__version__}"
PERM = np.array([[-1.0, 0, 0, 5], [0, 0, 2, 0], [0, 1.5, 0, -7], [0, 0, 0, 1]])
OBLIQUE = np.array(
    [[0.0, -1.2, 0.3, 10.0], [0.9, 0.0, 0.1, -20.5], [0.2, 0.1, 2.5, 7.25], [0, 0, 0, 1]]
)


def _values(shape, dtype):
    dt = np.dtype(dtype)
    if dt.kind == "c":
        return (RNG.normal(size=shape) + 1j * RNG.normal(size=shape)).astype(dt)
    if dt.kind == "f":
        return RNG.normal(size=shape).astype(dt)
    info = np.iinfo(dt)
    return RNG.integers(max(info.min, -100), min(info.max, 100), shape).astype(dt)


def _image(data, affine, endian="<", dtype=None, slope=None):
    img = nib.Nifti1Image(data, affine, header=nib.Nifti1Header(endianness=endian))
    img.set_data_dtype(data.dtype if dtype is None else dtype)
    if slope is not None:
        img.header.set_slope_inter(*slope)
    return img


def nifti_bytes() -> None:
    cases = {
        "i2_3d": _image(_values((5, 6, 7), "i2"), PERM),
        "f4_4d": _image(_values((4, 5, 3, 6), "f4"), np.diag([2.0, 2.0, 3.0, 1.0])),
        "u1_oblique": _image(_values((6, 5, 4), "u1"), OBLIQUE),
        "c8": _image(_values((3, 4, 5), "c8"), np.eye(4)),
        "i4_be": _image(_values((5, 6, 7), "i4"), PERM, endian=">"),
        "f8_be_4d": _image(_values((3, 4, 5, 2), "f8"), OBLIQUE, endian=">"),
        "scaled_i2": _image(RNG.normal(size=(5, 6, 7)) * 40, PERM, dtype="i2"),
        "slope_f4": _image(_values((4, 5, 6), "i2"), PERM, slope=(2.5, -3.0)),
        "tiny": _image(_values((1, 1, 1), "i2"), np.eye(4)),
    }
    files, outs = {}, {k: {} for k in ("data", "affine", "zooms")}
    for name, img in cases.items():
        raw = img.to_bytes()
        back = nib.Nifti1Image.from_bytes(raw)
        files[name] = {"x.nii": raw}
        data = np.asarray(back.dataobj)
        outs["data"][name] = data.astype(data.dtype.newbyteorder("="))
        outs["affine"][name] = np.asarray(back.affine, np.float64)
        outs["zooms"][name] = np.asarray(back.header.get_zooms(), np.float64)
    print(save("io_nifti_bytes", files, outs, VERSIONS))


def _pair_bytes(img) -> tuple[bytes, bytes]:
    fm = img.make_file_map()
    fm["header"].fileobj, fm["image"].fileobj = io.BytesIO(), io.BytesIO()
    img.to_file_map(fm)
    return fm["header"].fileobj.getvalue(), fm["image"].fileobj.getvalue()


def nifti_pair() -> None:
    files, outs = {}, {k: {} for k in ("array", "affine", "meta")}

    def add(name, data, affine, recipe="image", vector=False):
        img = nib.Nifti1Pair(data, affine)
        if recipe == "scanner":
            if vector:
                img.header.set_intent("vector")
            img.header["qform_code"], img.header["sform_code"] = 1, 0
        hdr, body = _pair_bytes(img)
        files[name] = {"x.hdr": hdr, "x.img": body}
        outs["array"][name], outs["affine"][name] = data, affine
        outs["meta"][name] = np.array(json.dumps({"recipe": recipe, "vector": vector}))

    for dtype in ("i1", "u1", "i2", "u2", "i4", "u4", "f4", "f8", "c8", "c16"):
        add(f"{dtype}_perm", _values((5, 6, 7), dtype), PERM)
    add("f4_eye_4d", _values((4, 5, 3, 2), "f4"), np.eye(4))
    add("f4_fortran", np.asfortranarray(_values((5, 6, 7), "f4")), PERM)
    add("i2_be", _values((5, 6, 7), "i2").astype(">i2"), PERM)
    add("f4_strided", _values((8, 9, 10), "f4")[::2, 1:, ::3], np.eye(4))
    add("f4_oblique", _values((5, 6, 7), "f4"), OBLIQUE)
    add("scanner_c1", _values((4, 5, 6), "f4"), PERM, "scanner")
    data3 = _values((3, 4, 5, 6), "f4")[None].transpose(2, 3, 4, 0, 1)
    add("scanner_c3", data3, PERM, "scanner", vector=True)
    print(save("io_nifti_pair", files, outs, VERSIONS))


if __name__ == "__main__":
    nifti_bytes()
    nifti_pair()
