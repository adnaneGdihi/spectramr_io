"""`resolve_h5_key` / `list_h5_keys` vs the owner's `_resolve_h5_tensor_key`, fed `list(f.keys())`.

A group at the root is a key, as in `h5py.File.keys()`. A file with one key returns it whatever it
is (the owner does not look at the kind). The error text is the owner's, with the path as given.
"""

import glob
import os

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
from pathlib import Path  # noqa: E402

from spectramr.data.io_strategies import _resolve_h5_tensor_key as owner  # noqa: E402

DB = "/project/johnsson/agdihi/gan_mri/databases"


def outcome(fn):
    try:
        return ("ok", fn())
    except ValueError as e:
        return ("err", str(e))


def both(path, prefs):
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
    assert native.list_h5_keys(str(path)) == keys
    want = outcome(lambda: owner(Path(path), keys, prefs))
    got = outcome(lambda: native.resolve_h5_key(str(path), list(prefs)))
    assert got == want
    return got


def make(path, names=(), groups=(), track=False):
    with h5py.File(path, "w", track_order=track) as f:
        for n in names:
            f.create_dataset(n, data=np.zeros((2, 3), "<f4"))
        for g in groups:
            f.create_group(g).create_dataset("inner", data=np.int16(1))


PREFS = [
    [],
    ["kspace"],
    ["missing"],
    ["missing", "b"],
    ["b", "a"],
    ["a", "b"],
    ["a/inner"],
    ["", "x"],
    ["it's"],
]


@pytest.mark.parametrize("prefs", PREFS)
@pytest.mark.parametrize(
    "names,groups",
    [
        ((), ()),
        (("only",), ()),
        ((), ("g",)),
        (("a",), ("g",)),
        (("b", "a", "kspace"), ()),
        (("b", "a"), ("c",)),
        (("it's", 'say "hi"', "back\\slash", "é"), ()),
        (("Z", "a", "_", "A", "a-b"), ()),
    ],
)
def test_synthetic_files(tmp_path, names, groups, prefs):
    p = tmp_path / "f.h5"
    make(p, names, groups)
    both(p, prefs)


def test_single_root_group_is_the_key(tmp_path):
    p = tmp_path / "g.h5"
    make(p, (), ("grp",))
    assert both(p, ["kspace"]) == ("ok", "grp")


def test_creation_order_files_use_h5py_order(tmp_path):
    p = tmp_path / "o.h5"
    make(p, ("z", "b", "y"), (), track=True)
    assert native.list_h5_keys(str(p)) == ["z", "b", "y"]
    both(p, ["y"])
    both(p, ["nope"])


def test_no_match_raises_listing_keys(tmp_path):
    p = tmp_path / "n.h5"
    make(p, ("kspace", "reconstruction_rss"))
    kind, msg = both(p, ["image"])
    assert kind == "err" and "['kspace', 'reconstruction_rss']" in msg and str(p) in msg
    with pytest.raises(ValueError, match="refusing to guess"):
        native.resolve_h5_key(str(p), ["image"])


def test_preference_order_wins_over_file_order(tmp_path):
    p = tmp_path / "p.h5"
    make(p, ("a", "b", "c"))
    assert native.resolve_h5_key(str(p), ["c", "a"]) == "c"
    assert native.resolve_h5_key(str(p), ["x", "b", "a"]) == "b"


def test_missing_and_non_hdf5_files(tmp_path):
    with pytest.raises(OSError):
        native.list_h5_keys(str(tmp_path / "absent.h5"))
    p = tmp_path / "x.h5"
    p.write_bytes(b"not hdf5")
    with pytest.raises((OSError, ValueError)):
        native.list_h5_keys(str(p))


def real_files():
    out = sorted(glob.glob(f"{DB}/m4raw/data/gre_data/gre_data/*.h5"))[:2]
    out += sorted(glob.glob(f"{DB}/m4raw/data/multicoil_train/*/*.h5"))[:1]
    out += sorted(glob.glob(f"{DB}/m4raw/nex_averaged_registered/*/multicoil_train/*/*.h5"))[:1]
    out += sorted(glob.glob(f"{DB}/brain/fastmri/sim2rank_data/*.h5"))[:3]
    return out


@pytest.mark.parametrize(
    "path", real_files() or [pytest.param("", marks=pytest.mark.skip("no real h5 present"))]
)
@pytest.mark.parametrize(
    "prefs", [[], ["kspace"], ["reconstruction_rss", "kspace"], ["image"], ["x", "kspace"]]
)
def test_real_files(path, prefs):
    if not os.path.exists(path):
        pytest.skip("absent")
    both(path, prefs)
