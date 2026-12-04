"""ISMRMRD files whose header table declares more rows, or larger chunks, than the file stores.

`bomb_btree` and `bomb_implicit` are h5py-written files with one field patched in place: the
dataspace extent, the chunk dims and (for the B-tree) the chunk size of the index entry. Each
patch finds its bytes by the message structure, not by a fixed offset, and must match exactly
once, so a different libhdf5 layout fails loudly instead of patching the wrong bytes.
"""

import h5py
import numpy as np
from h5py import h5d, h5p, h5s

ROWS_BTREE = 5_772_000  # 2 GiB of table rows: 5_772_000 x 372 bytes
ROWS_IMPLICIT = 0xFFFF  # the v4 layout stores chunk dims in 2 bytes here, so 65535 rows (24 MiB)


def _zeros(T, n):
    arr = np.zeros(n, T.ACQ_DT)
    arr["data"] = [np.zeros(0, np.float32)] * n
    arr["traj"] = [np.zeros(0, np.float32)] * n
    return arr


def _xml(f, T):
    f["dataset"].create_dataset("xml", data=[T.XML.encode()], dtype=h5py.vlen_dtype(bytes))


def _u(b, i, n):
    return int.from_bytes(b[i : i + n], "little")


def _put(b, i, n, v):
    b[i : i + n] = int(v).to_bytes(n, "little")


M32 = 0xFFFFFFFF


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M32


def _lookup3(key):
    """Bob Jenkins' `hashlittle(key, 0)`: the checksum libhdf5 stores at the end of v2 headers."""
    a = b = c = (0xDEADBEEF + len(key)) & M32
    i, n = 0, len(key)
    while n > 12:
        a = (a + _u(key, i, 4)) & M32
        b = (b + _u(key, i + 4, 4)) & M32
        c = (c + _u(key, i + 8, 4)) & M32
        a, b, c = _mix(a, b, c)
        i, n = i + 12, n - 12
    if n == 0:
        return c
    t = bytes(key[i:]) + bytes(12 - n)
    a = (a + _u(t, 0, 4)) & M32
    b = (b + _u(t, 4, 4)) & M32
    c = (c + _u(t, 8, 4)) & M32
    return _final(a, b, c)[2]


def _mix(a, b, c):
    a = (a - c) & M32
    a ^= _rot(c, 4)
    c = (c + b) & M32
    b = (b - a) & M32
    b ^= _rot(a, 6)
    a = (a + c) & M32
    c = (c - b) & M32
    c ^= _rot(b, 8)
    b = (b + a) & M32
    a = (a - c) & M32
    a ^= _rot(c, 16)
    c = (c + b) & M32
    b = (b - a) & M32
    b ^= _rot(a, 19)
    a = (a + c) & M32
    c = (c - b) & M32
    c ^= _rot(b, 4)
    b = (b + a) & M32
    return a, b, c


def _final(a, b, c):
    c ^= b
    c = (c - _rot(b, 14)) & M32
    a ^= c
    a = (a - _rot(c, 11)) & M32
    b ^= a
    b = (b - _rot(a, 25)) & M32
    c ^= b
    c = (c - _rot(b, 16)) & M32
    a ^= c
    a = (a - _rot(c, 4)) & M32
    b ^= a
    b = (b - _rot(a, 14)) & M32
    c ^= b
    c = (c - _rot(b, 24)) & M32
    return a, b, c


def _ohdr_v2_spans(b):
    """(start, end) of every version-2 object header chunk 0 in `b`, end exclusive of its checksum."""
    out = []
    i = b.find(b"OHDR")
    while i >= 0:
        flags = b[i + 5]
        off = i + 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
        size_len = 1 << (flags & 3)
        end = off + size_len + _u(b, off, size_len)
        if end + 4 <= len(b):
            out.append((i, end))
        i = b.find(b"OHDR", i + 1)
    return out


def _fix_ohdr_checksums(b):
    for start, end in _ohdr_v2_spans(b):
        b[end : end + 4] = _lookup3(bytes(b[start:end])).to_bytes(4, "little")


def _ohdr_checksums_hold(b):
    return all(_lookup3(bytes(b[s:e])) == _u(b, e, 4) for s, e in _ohdr_v2_spans(b))


def _one(hits, what):
    if len(hits) != 1:
        raise AssertionError(f"expected one {what}, found {len(hits)} at {hits}")
    return hits[0]


def _patch_dataspace(b, old, new):
    """Dataspace message, version 1 or 2, rank 1: the extent (and max extent, when stored)."""
    hits = []
    for i in range(len(b) - 16):
        if b[i + 1] != 1 or b[i + 2] not in (0, 1):
            continue
        if b[i] == 1 and b[i + 3] == 0 and _u(b, i + 8, 8) == old:
            hits.append((i, 8, 8 + 8 * (b[i + 2] & 1)))
        elif b[i] == 2 and b[i + 3] == 1 and _u(b, i + 4, 8) == old:
            hits.append((i, 4, 4 + 8 * (b[i + 2] & 1)))
    if len(hits) != 1:
        raise AssertionError(f"expected one dataspace of {old} rows, found {len(hits)}")
    i, dims_at, max_at = hits[0]
    _put(b, i + dims_at, 8, new)
    if max_at and _u(b, i + max_at, 8) == old:
        _put(b, i + max_at, 8, new)


def _patch_v3_chunk_dims(b, old, new, elem):
    """Layout message v3, chunked, two dims (rows, element size): the rows-per-chunk field."""
    hits = [
        i
        for i in range(len(b) - 20)
        if b[i] == 3 and b[i + 1] == 2 and b[i + 2] == 2
        and _u(b, i + 11, 4) == old and _u(b, i + 15, 4) == elem
    ]  # fmt: skip
    _put(b, _one(hits, "v3 chunk layout of the declared rows") + 11, 4, new)


def _patch_v4_implicit_dims(b, old, new, elem):
    """Layout message v4, chunked, implicit index: its chunk dims are 2-byte encoded."""
    hits = [
        i
        for i in range(len(b) - 12)
        if b[i] == 4 and b[i + 1] == 2 and b[i + 3] == 2 and b[i + 4] == 2
        and _u(b, i + 5, 2) == old and _u(b, i + 7, 2) == elem and b[i + 9] == 2
    ]  # fmt: skip
    if not 0 <= new <= 0xFFFF:
        raise ValueError("v4 implicit chunk dims hold two bytes")
    _put(b, _one(hits, "v4 implicit layout of the chunk rows") + 5, 2, new)


def _patch_btree_chunk_size(b, stored, new):
    """The one B-tree v1 leaf (raw data, one entry, unfiltered-size key) that stores `stored` bytes."""
    hits = [
        t
        for t in range(len(b) - 40)
        if b[t : t + 4] == b"TREE" and b[t + 4] == 1 and b[t + 5] == 0 and _u(b, t + 6, 2) == 1
        and _u(b, t + 24, 4) == stored and _u(b, t + 28, 4) == 0
    ]  # fmt: skip
    _put(b, _one(hits, "chunk B-tree leaf") + 24, 4, new)


def write_bomb_btree(path, T, *, r0=1000):
    """Deflate, B-tree v1 index, one chunk; the index entry claims 0xFFFFFFFF stored bytes."""
    with h5py.File(path, "w") as f:
        g = f.create_group("dataset")
        d = g.create_dataset("data", data=_zeros(T, r0), chunks=(r0,), compression="gzip")
        stored, elem = d.id.get_storage_size(), d.id.get_type().get_size()
        _xml(f, T)
    with open(path, "rb") as fh:
        buf = bytearray(fh.read())
    _patch_dataspace(buf, r0, ROWS_BTREE)
    _patch_v3_chunk_dims(buf, r0, ROWS_BTREE, elem)
    _patch_btree_chunk_size(buf, stored, 0xFFFFFFFF)
    _fix_ohdr_checksums(buf)
    with open(path, "wb") as fh:
        fh.write(bytes(buf))
    return path


def write_bomb_implicit(path, T, *, r0=16, cdim0=8):
    """Unfiltered, implicit index (early allocation), one chunk covering every declared row."""
    with h5py.File(path, "w", libver="latest") as f:
        g = f.create_group("dataset")
        tid = g.create_dataset("tmp", data=_zeros(T, r0)).id.get_type()
        elem = tid.get_size()
        del g["tmp"]
        plist = h5p.create(h5p.DATASET_CREATE)
        plist.set_chunk((cdim0,))
        plist.set_alloc_time(h5d.ALLOC_TIME_EARLY)
        h5d.create(g.id, b"data", tid, h5s.create_simple((r0,)), dcpl=plist)
        _xml(f, T)
    with open(path, "rb") as fh:
        buf = bytearray(fh.read())
    _patch_dataspace(buf, r0, ROWS_IMPLICIT)
    _patch_v4_implicit_dims(buf, cdim0, ROWS_IMPLICIT, elem)
    _fix_ohdr_checksums(buf)
    with open(path, "wb") as fh:
        fh.write(bytes(buf))
    return path


def write_single_chunk(path, T, acq):
    """A real, fully stored, unfiltered table in one chunk (the SingleChunk index)."""
    heads, data, traj = acq
    arr = np.zeros(len(heads), T.ACQ_DT)
    for i in range(len(heads)):
        arr[i]["head"] = heads[i]
        arr[i]["data"] = np.ascontiguousarray(data[i]).view(np.float32).ravel()
        arr[i]["traj"] = traj[i].ravel()
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("dataset").create_dataset("data", data=arr, chunks=(len(heads),))
        _xml(f, T)
    return path
