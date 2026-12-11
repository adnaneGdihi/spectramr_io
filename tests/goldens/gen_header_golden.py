"""Freeze nibabel / scipy / h5py output for ``test_header_small.py`` into three goldens.

Run: ``source gan_mri/.venv/bin/activate; python tests/goldens/gen_header_golden.py`` (no spectramr).

- ``io_header.npz``: inputs (variants ``aff``, ``data``, ``pts``) and nibabel's
  ``aff2axcodes`` (``codes``), ``as_closest_canonical`` (``canon_data``, ``canon_aff``) and
  ``apply_affine`` (``applied``) per case.
- ``io_mat_list.npz``: ``.mat`` files and their listing as JSON (variant ``whos``): v5 from
  ``scipy.io.whosmat``; v7.3 from h5py, since scipy refuses v7.3 (reversed dataspace, the
  ``MATLAB_class`` attribute, an empty variable's stored dims).
- ``io_morph.npz``: FreeSurfer morphometry files and ``nibabel.freesurfer.read_morph_data``.
"""

from __future__ import annotations

import itertools
import json
import struct
import tempfile
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import scipy
import scipy.io
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _golden import save  # noqa: E402

RNG = np.random.default_rng(20261210)
VERSIONS = (
    f"nibabel={nib.__version__} scipy={scipy.__version__} h5py={h5py.__version__} "
    f"numpy={np.__version__}"
)
HEAD = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, synthetic".ljust(116) + b"\0" * 8 + b"\x00\x01IM"


def _affines() -> dict[str, np.ndarray]:
    out = {}
    zoom = np.array([1.5, 2.0, 2.5])
    for k, (perm, signs) in enumerate(
        itertools.product(itertools.permutations(range(3)), itertools.product([1, -1], repeat=3))
    ):
        a = np.eye(4)
        a[:3, :3] = 0
        for j in range(3):
            a[perm[j], j] = signs[j] * zoom[j]
        a[:3, 3] = [10.0, -20.5, 3.25]
        out[f"signed{k:02d}"] = a
    for k in range(8):
        q, _ = np.linalg.qr(RNG.standard_normal((3, 3)))
        a = np.eye(4)
        a[:3, :3] = q * RNG.uniform(0.3, 4.0, 3)
        a[:3, 3] = RNG.uniform(-200, 200, 3)
        out[f"oblique{k}"] = a
    out["oblique_named"] = np.array(
        [[0.0, -1.2, 0.3, 10.0], [0.9, 0.0, 0.1, -20.5], [0.2, 0.1, 2.5, 7.25], [0, 0, 0, 1]]
    )
    out["sheared"] = np.array(
        [[2.0, 0.4, 0.0, 1], [0.0, 3.0, 0.2, 2], [0.0, 0.0, 1.0, 3], [0, 0, 0, 1]]
    )
    return out


def header() -> None:
    aff = _affines()
    outs: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in ("aff", "data", "codes", "canon_data", "canon_aff", "pts", "applied")
    }
    dtypes = ["int16", "float32", "uint8", "float64"]
    for k, (name, a) in enumerate(aff.items()):
        shape = (3, 4, 5) if k % 3 else (3, 4, 5, 2)
        data = RNG.integers(0, 100, shape).astype(dtypes[k % 4])
        img = nib.as_closest_canonical(nib.Nifti1Image(data, a))
        outs["aff"][name], outs["data"][name] = a, data
        outs["codes"][name] = np.array(nib.aff2axcodes(a), "U1")
        outs["canon_data"][name] = np.asarray(img.dataobj)
        outs["canon_aff"][name] = np.asarray(img.affine, np.float64)
    a = aff["oblique1"]
    pts = {
        "p1": RNG.normal(size=3),
        "p2": RNG.normal(size=(7, 3)) * 50,
        "p3": RNG.normal(size=(2, 3, 3)),
        "p0": np.zeros((0, 3)),
        "int": RNG.integers(-20, 20, (5, 3)),
        "f32": RNG.normal(size=(4, 3)).astype(np.float32),
        "exact": np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]),
    }
    for name, p in pts.items():
        outs["aff"][f"apply_{name}"], outs["pts"][name] = a, p
        outs["applied"][name] = nib.affines.apply_affine(a, p)
    a43 = a[:3]  # (3, 4): maps 3-D points to 3-D, bottom row absent
    outs["pts"]["rect"] = pts["p2"]
    outs["applied"]["rect"] = nib.affines.apply_affine(np.vstack([a43, [0, 0, 0, 1]])[:, :], pts["p2"])
    wide = np.array([[2.0, 0, 1.0], [0, 3.0, -1.0], [0, 0, 1.0]])
    outs["aff"]["apply_2d"] = wide
    outs["pts"]["two_d"] = RNG.normal(size=(6, 2))
    outs["applied"]["two_d"] = nib.affines.apply_affine(wide, outs["pts"]["two_d"])
    print(save("io_header", {}, outs, VERSIONS))


def _v73(path: Path, build) -> None:
    with h5py.File(path, "w", userblock_size=512) as f:
        build(f)
    raw = bytearray(path.read_bytes())
    raw[: len(HEAD)] = HEAD
    path.write_bytes(bytes(raw))


def _matlab(f, name, arr, cls):
    d = f.create_dataset(name, data=arr)
    d.attrs["MATLAB_class"] = np.bytes_(cls)
    return d


def _build_v73(f) -> None:
    _matlab(f, "a_double", RNG.normal(size=(4, 3)), "double")  # MATLAB 3x4
    _matlab(f, "b_single3d", RNG.normal(size=(2, 3, 4)).astype("f4"), "single")
    _matlab(f, "c_int16", np.zeros((5, 1), "i2"), "int16")
    _matlab(f, "d_logical", np.ones((2, 2), "u1"), "logical")
    _matlab(f, "e_char", np.zeros((3, 1), "u2"), "char")
    ct = np.dtype([("real", "f8"), ("imag", "f8")])
    _matlab(f, "f_complex", np.zeros((6, 2), ct), "double")
    d = _matlab(f, "g_empty", np.array([0, 3], "u8"), "double")
    d.attrs["MATLAB_empty"] = np.uint8(1)
    g = f.create_group("h_struct")
    g.attrs["MATLAB_class"] = np.bytes_("struct")
    _matlab(g, "x", np.zeros((1, 1)), "double")
    _matlab(g, "y", np.zeros((2, 3)), "double")
    f.create_group("#refs#")


def _whos_v73(path: Path) -> list:
    out = []
    with h5py.File(path, "r") as f:
        for name in f:
            if name.startswith("#"):
                continue
            o = f[name]
            cls = o.attrs["MATLAB_class"].decode()
            if "MATLAB_empty" in o.attrs:
                shape = [int(n) for n in o[()]]
            elif isinstance(o, h5py.Group):
                shape = [1, 1]
            else:
                shape = list(o.shape[::-1])
            if cls == "char":  # as whosmat: the character axis folds into the string
                shape = shape[:-1]
            out.append([name, shape, cls])
    return out


def mat_list() -> None:
    files: dict[str, dict[str, bytes]] = {}
    outs: dict[str, dict[str, np.ndarray]] = {"whos": {}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mixed = {
            "x": RNG.normal(size=(3, 4, 2)),
            "s": RNG.normal(size=(2, 2)).astype("f4"),
            "i": np.arange(6, dtype="i2").reshape(2, 3),
            "u": np.arange(4, dtype="u8"),
            "flag": np.array([[True, False]]),
            "z": RNG.normal(size=(2, 2)) + 1j * RNG.normal(size=(2, 2)),
            "txt": "hello",
            "st": {"a": 1.0, "b": np.zeros((2, 2))},
            "cl": np.array([1.0, "two"], dtype=object),
            "nothing": np.zeros((0, 3)),
        }
        cases = {
            "v5_plain": (mixed, False),
            "v5_compressed": (mixed, True),
            "v5_one": ({"only": np.eye(3)}, True),
            "v5_empty": ({}, False),
        }
        for case, (vars_, comp) in cases.items():
            p = root / f"{case}.mat"
            scipy.io.savemat(p, vars_, do_compression=comp)
            files[case] = {p.name: p.read_bytes()}
            outs["whos"][case] = np.array(json.dumps(scipy.io.whosmat(p)))
        p = root / "v73_mixed.mat"
        _v73(p, _build_v73)
        files["v73_mixed"] = {p.name: p.read_bytes()}
        outs["whos"]["v73_mixed"] = np.array(json.dumps(_whos_v73(p)))
        p = root / "v73_none.mat"
        _v73(p, lambda f: None)
        files["v73_none"] = {p.name: p.read_bytes()}
        outs["whos"]["v73_none"] = np.array(json.dumps([]))
    print(save("io_mat_list", files, outs, VERSIONS))


def _old_curv(values: np.ndarray) -> bytes:
    n = len(values)
    return n.to_bytes(3, "big") + (0).to_bytes(3, "big") + (values * 100).astype(">i2").tobytes()


def morph() -> None:
    files: dict[str, dict[str, bytes]] = {}
    outs: dict[str, dict[str, np.ndarray]] = {"values": {}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        new = {
            "new_small": RNG.normal(size=17).astype("f4"),
            "new_empty": np.zeros(0, "f4"),
            "new_special": np.array([0.0, -0.0, np.inf, -np.inf, 1e-30, 3.4e38], "f4"),
            "new_big": RNG.normal(size=40_000).astype("f4"),
        }
        for case, v in new.items():
            p = root / f"{case}.curv"
            nib.freesurfer.write_morph_data(p, v)
            files[case] = {p.name: p.read_bytes()}
            outs["values"][case] = np.asarray(nib.freesurfer.read_morph_data(p), np.float32)
        old = np.round(RNG.uniform(-3, 3, 25), 2)
        p = root / "old_small.curv"
        p.write_bytes(_old_curv(old))
        files["old_small"] = {p.name: p.read_bytes()}
        outs["values"]["old_small"] = np.asarray(nib.freesurfer.read_morph_data(p), np.float32)
        tr = root / "truncated.curv"
        tr.write_bytes(struct.pack(">3B3i", 255, 255, 255, 10, 0, 1) + np.ones(4, ">f4").tobytes())
        files["truncated"] = {tr.name: tr.read_bytes()}
    print(save("io_morph", files, outs, VERSIONS))


if __name__ == "__main__":
    header()
    mat_list()
    morph()
