"""Freeze h5py output for ``test_h5_rewrite.py`` into ``io_h5_rewrite.npz``.

Run: ``source gan_mri/.venv/bin/activate; python tests/goldens/gen_h5_rewrite_golden.py``.

Per case ``c``: the source file (``in__c__src.h5``), the call's inputs (variants ``new`` and
``add``: arrays by ``<case>@<key>``) and what h5py produced: variant ``arr`` (every numeric
dataset), and ``tree`` (JSON: path -> kind, dtype, shape, attributes; ``/`` is the root). The
rewrite is ``data/contrast_registration.py::write_kspace_copy`` (``File.copy`` of every member
but the replaced and dropped ones, attributes updated onto the root), append is mode ``"a"``.
The ``bad_*`` cases are sources the native copy refuses.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _golden import save  # noqa: E402

RNG = np.random.default_rng(20261212)
VERSIONS = f"h5py={h5py.__version__} numpy={np.__version__}"
KSPACE_CHUNKS = (1, 2, 4, 5)


def norm(v):
    """JSON-able, type-preserving form of an attribute value (the test has the same function)."""
    if isinstance(v, str):
        return {"str": v}
    if isinstance(v, (bytes, np.bytes_)):
        return {"bytes": bytes(v).hex()}
    if isinstance(v, np.ndarray) and v.dtype.kind in "OSU" or isinstance(v, list):
        return {"strs": [x if isinstance(x, str) else bytes(x).decode() for x in v]}
    a = np.asarray(v)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "value": a.tolist()}


def dump(path: Path, case: str, arrays: dict) -> dict:
    tree = {}
    with h5py.File(path, "r") as f:
        tree["/"] = {"kind": "root", "attrs": {k: norm(v) for k, v in f.attrs.items()}}

        def visit(name, obj):
            attrs = {k: norm(v) for k, v in obj.attrs.items()}
            if isinstance(obj, h5py.Group):
                tree[name] = {"kind": "group", "attrs": attrs}
            elif obj.dtype.kind == "O":
                tree[name] = {"kind": "text", "hex": obj[()].hex() if isinstance(obj[()], bytes) else obj[()].encode().hex(), "attrs": attrs}
            else:
                data = obj[()]
                tree[name] = {"kind": "array", "dtype": data.dtype.str, "shape": list(data.shape), "attrs": attrs}
                arrays[f"{case}@{name.replace('/', '.')}"] = np.asarray(data)

        f.visititems(visit)
    return tree


def build_source(path: Path) -> None:
    ks = (RNG.normal(size=(3, 2, 4, 5)) + 1j * RNG.normal(size=(3, 2, 4, 5))).astype("c8")
    with h5py.File(path, "w") as f:
        d = f.create_dataset("kspace", data=ks, chunks=KSPACE_CHUNKS, compression="gzip", shuffle=True)
        d.attrs["unit"] = "a.u."
        d.attrs["scale"] = np.float32(2.5)
        f.create_dataset("reconstruction_rss", data=RNG.normal(size=(3, 4, 5)).astype("f4"))
        f.create_dataset("reconstruction_esc", data=RNG.normal(size=(3, 4, 5)).astype("f4"))
        f["ismrmrd_header"] = "<xml>café</xml>"
        f.create_group("meta/sub")
        f["meta/sub/gain"] = np.arange(6, dtype="<i2").reshape(2, 3)
        f["meta/sub/gain"].attrs["note"] = ["a", "bc"]
        f["meta/flag"] = np.array([True, False])
        f["meta/empty"] = np.zeros((0, 3), "f8")
        f["scalar"] = np.float64(4.5)
        f.attrs["acquisition"] = "T1"
        f.attrs["max"] = np.float64(3.5)
        f.attrs["norm"] = np.float32(1.25)
        f.attrs["tags"] = ["x", "yz"]
        f.attrs["vec"] = np.arange(4, dtype="<i4")
        f.attrs["raw"] = b"ascii"


def build_bad(path: Path, kind: str) -> None:
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(3.0)
        if kind == "group_attrs":
            f.create_group("g")["y"] = np.arange(2.0)
            f["g"].attrs["k"] = 1
        elif kind == "empty_group":
            f.create_group("g")
        elif kind == "fixed_attr":
            f.attrs.create("fixed", data=np.array(b"abc", dtype="S3"))
        elif kind == "string_array":
            f.create_dataset("names", data=np.array(["a", "b"], dtype=h5py.string_dtype()))
        elif kind == "fixed_string":
            f.create_dataset("fs", data=np.array(b"abc", dtype="S3"))


def main() -> None:
    files, outs = {}, {k: {} for k in ("arr", "tree", "new", "add", "call")}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "src.h5"
        build_source(src)
        raw = src.read_bytes()
        new_ks = (RNG.normal(size=(3, 2, 4, 5)) + 1j * RNG.normal(size=(3, 2, 4, 5))).astype("c8")
        rewrite_attrs = {"acquisition": "T2", "dropped_kspace_derived_datasets": ["reconstruction_esc", "reconstruction_rss"], "seq": np.int32(3)}

        def case(name, call, producer):
            files[name] = {"src.h5": raw}
            outs["call"][name] = np.array(json.dumps(call))
            out = root / f"{name}.h5"
            shutil_copy = root / f"{name}_in.h5"
            shutil_copy.write_bytes(raw)
            producer(shutil_copy, out)
            outs["tree"][name] = np.array(json.dumps(dump(out, name, outs["arr"])))

        def rewrite(srcp, out):
            with h5py.File(srcp, "r") as s, h5py.File(out, "w") as d:
                dropped = [k for k in s if k.startswith("reconstruction_")]
                for k in s:
                    if k != "kspace" and k not in dropped:
                        s.copy(k, d)
                o = s["kspace"]
                nd = d.create_dataset("kspace", data=new_ks, chunks=KSPACE_CHUNKS)
                nd.attrs.update(o.attrs)
                d.attrs.update(s.attrs)
                d.attrs.update(rewrite_attrs)

        outs["new"]["rewrite_full@kspace"] = new_ks
        case("rewrite_full", {"op": "rewrite", "replace": ["kspace"], "drop_prefix": "reconstruction_", "chunks": list(KSPACE_CHUNKS)}, rewrite)
        outs["new"]["rewrite_full@attrs_seq"] = np.int32(3)

        def copy_only(srcp, out):
            with h5py.File(srcp, "r") as s, h5py.File(out, "w") as d:
                for k in s:
                    s.copy(k, d)
                d.attrs.update(s.attrs)
                d.attrs["acquisition"] = "PD"

        case("rewrite_copy", {"op": "rewrite", "replace": [], "drop_prefix": None}, copy_only)

        add = {"extra": RNG.normal(size=(2, 3)).astype("f4"), "extra2/deep/z": np.arange(5, dtype="i1"), "cplx": new_ks[0, 0].copy()}
        for k, v in add.items():
            outs["add"][f"append_existing@{k.replace('/', '.')}"] = v

        def append(srcp, out):
            with h5py.File(srcp, "a") as f:
                for k, v in add.items():
                    f.create_dataset(k, data=v)
                f.attrs["added"] = "yes"
                f.attrs["acquisition"] = "T2"
                f.attrs["names"] = ["p", "q"]
            out.write_bytes(srcp.read_bytes())

        case("append_existing", {"op": "append", "arrays": list(add)}, append)

        def append_fresh(srcp, out):
            with h5py.File(out, "w") as f:
                for k, v in add.items():
                    f.create_dataset(k, data=v)
                f.attrs["added"] = "yes"
                f.attrs["acquisition"] = "T2"
                f.attrs["names"] = ["p", "q"]

        case("append_fresh", {"op": "append", "arrays": list(add), "fresh": True}, append_fresh)
        for name in ("group_attrs", "empty_group", "fixed_attr", "string_array", "fixed_string"):
            p = root / f"bad_{name}.h5"
            build_bad(p, name)
            files[f"bad_{name}"] = {"src.h5": p.read_bytes()}
    print(save("io_h5_rewrite", files, outs, VERSIONS))


if __name__ == "__main__":
    main()
