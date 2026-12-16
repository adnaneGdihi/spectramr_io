"""``write.rewrite_h5`` and ``write.append_h5`` against goldens frozen from h5py
(``goldens/gen_h5_rewrite_golden.py``): the output file is read back with the native probes and
compared to what h5py wrote (tree, attributes, strings, every array bitwise). Standalone: run
with ``pytest --noconftest``.

Pinned differences: a copied fixed-length string attribute or dataset, a group attribute, an
empty group and a non-scalar string dataset raise ``NotImplementedError`` naming the object
(h5py copies them); a copy is atomic (temp sibling, rename) and holds the carried datasets in
memory.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from _golden import Golden, same_bits

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
from spectramr_io import write  # noqa: E402

G = Golden("io_h5_rewrite")
CHUNKS = (1, 2, 4, 5)
REWRITE_ATTRS = {
    "acquisition": "T2",
    "dropped_kspace_derived_datasets": ["reconstruction_esc", "reconstruction_rss"],
    "seq": np.int32(3),
}
APPEND_ATTRS = {"added": "yes", "acquisition": "T2", "names": ["p", "q"]}


def norm(v):
    if isinstance(v, str):
        return {"str": v}
    if isinstance(v, (bytes, np.bytes_)):
        return {"bytes": bytes(v).hex()}
    if isinstance(v, np.ndarray) and v.dtype.kind in "OSU" or isinstance(v, list):
        return {"strs": [x if isinstance(x, str) else bytes(x).decode() for x in v]}
    a = np.asarray(v)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "value": a.tolist()}


def dump(path, case):
    """The golden's ``tree`` and arrays, read through the native probes and readers."""
    p = str(path)
    attrs = lambda name: {k: norm(v) for k, v in native.hdf5_attrs(p, name).items()}  # noqa: E731
    tree, arrays = {"/": {"kind": "root", "attrs": attrs("/")}}, {}

    def walk(group):
        for name, kind, _shape, dtype in native.hdf5_members(p, group or "/"):
            full = f"{group}/{name}" if group else name
            if kind == "group":
                tree[full] = {"kind": "group", "attrs": attrs(full)}
                walk(full)
            elif dtype is None or dtype.kind == "O":
                tree[full] = {"kind": "text", "hex": native.hdf5_string(p, full).hex(), "attrs": attrs(full)}
            else:
                data, _ = native.read_hdf5(p, full)
                info = {"kind": "array", "dtype": data.dtype.str, "shape": list(data.shape)}
                tree[full] = {**info, "attrs": attrs(full)}
                arrays[f"{case}@{full.replace('/', '.')}"] = data

    walk("")
    return tree, arrays


def check(path, case):
    tree, arrays = dump(path, case)
    assert tree == json.loads(G.out("tree", case).item())
    want = {k: G.out("arr", k) for k in G.out_cases("arr") if k.startswith(f"{case}@")}
    assert arrays.keys() == want.keys()
    for k, v in arrays.items():
        assert same_bits(v, want[k]), k


def source(tmp_path, case="rewrite_full"):
    return G.materialize(case, tmp_path)


def test_rewrite_replaces_drops_and_keeps_attributes(tmp_path):
    dst = tmp_path / "out.h5"
    dropped = write.rewrite_h5(
        source(tmp_path),
        dst,
        replace={"kspace": G.out("new", "rewrite_full@kspace")},
        drop_prefix="reconstruction_",
        attrs=REWRITE_ATTRS,
        chunks={"kspace": CHUNKS},
    )
    assert dropped == ["reconstruction_esc", "reconstruction_rss"]
    check(dst, "rewrite_full")
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_rewrite_without_edits_copies_everything(tmp_path):
    dst = tmp_path / "copy.h5"
    assert write.rewrite_h5(source(tmp_path), dst, attrs={"acquisition": "PD"}) == []
    check(dst, "rewrite_copy")


def test_rewrite_in_place_and_tuple_prefixes(tmp_path):
    path = source(tmp_path)
    write.rewrite_h5(path, path, drop_prefix=("reconstruction_rss", "reconstruction_esc"),
                     replace={"kspace": G.out("new", "rewrite_full@kspace")}, chunks={"kspace": CHUNKS},
                     attrs=REWRITE_ATTRS)
    tree, _ = dump(path, "x")
    assert "reconstruction_rss" not in tree and "reconstruction_esc" not in tree and "kspace" in tree


@pytest.mark.parametrize("fresh", [False, True], ids=["existing", "fresh"])
def test_append_adds_datasets_and_attributes(tmp_path, fresh):
    case = "append_fresh" if fresh else "append_existing"
    path = tmp_path / "a.h5" if fresh else source(tmp_path, "append_existing")
    arrays = {k.split("@", 1)[1].replace(".", "/"): G.out("add", f"append_existing@{k.split('@', 1)[1]}")
              for k in G.out_cases("add")}
    write.append_h5(path, arrays, APPEND_ATTRS)
    check(path, case)


def test_planted_unsupported_sources_name_the_object(tmp_path):
    sub = tmp_path / "bad_string_array"
    sub.mkdir()
    src = G.materialize("bad_string_array", sub)
    with pytest.raises(NotImplementedError) as e:
        write.rewrite_h5(src, sub / "out.h5")
    assert all(n in str(e.value) for n in ("names", "only scalars"))
    assert not (sub / "out.h5").exists()


def _tree(path):
    import h5py

    out = {}
    with h5py.File(path) as f:
        out["/"] = {k: v.tobytes() if hasattr(v, "tobytes") else v for k, v in f.attrs.items()}

        def visit(name, o):
            attrs = {k: v.tobytes() if hasattr(v, "tobytes") else v for k, v in o.attrs.items()}
            out[name] = (attrs, o[()].tobytes() if isinstance(o, h5py.Dataset) else None)

        f.visititems(visit)
    return out


@pytest.mark.parametrize("case", ["bad_group_attrs", "bad_empty_group", "bad_fixed_attr", "bad_fixed_string"])
def test_sources_once_refused_are_now_carried(tmp_path, case):
    # Groups with attributes, empty groups and fixed-length ASCII strings were refused before the
    # writer carried them; the copy must now equal the source in h5py's eyes.
    src = G.materialize(case, tmp_path)
    write.rewrite_h5(src, tmp_path / "out.h5")
    assert _tree(src) == _tree(tmp_path / "out.h5")


def test_planted_option_errors_write_nothing(tmp_path):
    src, dst = source(tmp_path), tmp_path / "o.h5"
    k = G.out("new", "rewrite_full@kspace")
    with pytest.raises(ValueError, match='"nope"'):
        write.rewrite_h5(src, dst, replace={"nope": k})
    with pytest.raises(ValueError, match="outside drop_prefix"):
        write.rewrite_h5(src, dst, replace={"reconstruction_rss": k}, drop_prefix="reconstruction_")
    with pytest.raises(TypeError, match="drop_prefix"):
        write.rewrite_h5(src, dst, drop_prefix=3)
    with pytest.raises(ValueError, match="lzf"):
        write.rewrite_h5(src, dst, replace={"kspace": k}, compression="lzf")
    with pytest.raises(OSError):
        write.rewrite_h5(tmp_path / "missing.h5", dst)
    junk = tmp_path / "junk.h5"
    junk.write_bytes(b"not hdf5" * 20)
    with pytest.raises(OSError, match="not a readable HDF5"):
        write.rewrite_h5(junk, dst)
    cut = tmp_path / "cut.h5"
    cut.write_bytes(src.read_bytes()[:300])
    with pytest.raises(OSError):
        write.rewrite_h5(cut, dst)
    assert not dst.exists()


def test_planted_append_clashes_raise_and_keep_the_file(tmp_path):
    path = source(tmp_path, "append_existing")
    before = path.read_bytes()
    one = np.zeros(2)
    for key in ("kspace", "meta/sub", "kspace/x", "meta"):
        with pytest.raises(ValueError, match="append adds new datasets only"):
            write.append_h5(path, {key: one})
    with pytest.raises(ValueError, match="lzf"):
        write.append_h5(path, {"new": one}, compression="lzf")
    assert path.read_bytes() == before
