"""Writers of MetaImage, NRRD and GIPL files byte for byte, needing no imaging package.

Arrays are in file axis order (x first). Shared by the reader tests that compare with SimpleITK and
pynrrd and by those that must run without them.
"""

import gzip
import struct
import zlib

import numpy as np

MET = {
    np.dtype(np.int8): "MET_CHAR",
    np.dtype(np.uint8): "MET_UCHAR",
    np.dtype(np.int16): "MET_SHORT",
    np.dtype(np.uint16): "MET_USHORT",
    np.dtype(np.int32): "MET_INT",
    np.dtype(np.uint32): "MET_UINT",
    np.dtype(np.int64): "MET_LONG_LONG",
    np.dtype(np.uint64): "MET_ULONG_LONG",
    np.dtype(np.float32): "MET_FLOAT",
    np.dtype(np.float64): "MET_DOUBLE",
}
NRRD_TYPE = {
    np.dtype(np.int8): "int8",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.int16): "int16",
    np.dtype(np.uint16): "uint16",
    np.dtype(np.int32): "int32",
    np.dtype(np.uint32): "uint32",
    np.dtype(np.int64): "int64",
    np.dtype(np.uint64): "uint64",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
}
MAGIC = 4026526128
CODE = {
    np.dtype(np.uint8): 8,
    np.dtype(np.int8): 7,
    np.dtype(np.int16): 15,
    np.dtype(np.uint16): 16,
    np.dtype(np.float32): 64,
    np.dtype(np.float64): 65,
}


def _data(shape, dtype, seed=0):
    r = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return (r.standard_normal(shape) * 100).astype(dtype)
    info = np.iinfo(dtype)
    return r.integers(info.min, info.max, shape, endpoint=True, dtype=dtype)


def _mha_text(dims, dtype, *, tm, offset, spacing, big=False, compressed=None, channels=None):
    lines = [
        "ObjectType = Image",
        f"NDims = {len(dims)}",
        "BinaryData = True",
        f"BinaryDataByteOrderMSB = {'True' if big else 'False'}",
        "TransformMatrix = " + " ".join(f"{v:.17g}" for v in np.ravel(tm)),
        "Offset = " + " ".join(f"{v:.17g}" for v in offset),
        "ElementSpacing = " + " ".join(f"{v:.17g}" for v in spacing),
        "DimSize = " + " ".join(str(d) for d in dims),
        f"ElementType = {MET[np.dtype(dtype)]}",
    ]
    if channels is not None:
        lines.insert(0, f"ElementNumberOfChannels = {channels}")
    if compressed is not None:
        lines.append("CompressedData = True")
        lines.append(f"CompressedDataSize = {len(compressed)}")
    return "\n".join(lines) + "\n"


def write_mha(path, arr, *, tm=None, offset=(0, 0, 0), spacing=None, big=False, compress=False):
    """A single-file .mha: `arr` in file order (x first), optionally zlib and/or big-endian."""
    dims = arr.shape
    tm = np.eye(len(dims)) if tm is None else tm
    spacing = (1.0,) * len(dims) if spacing is None else spacing
    order = ">" if big else "<"
    stored = arr.astype(arr.dtype.newbyteorder(order)).tobytes(order="F")
    body = zlib.compress(stored, 6) if compress else stored
    head = _mha_text(
        dims,
        arr.dtype,
        tm=tm,
        offset=offset,
        spacing=spacing,
        big=big,
        compressed=body if compress else None,
    )
    path.write_bytes(head.encode() + b"ElementDataFile = LOCAL\n" + body)
    return path


def write_nrrd(
    path,
    arr,
    *,
    space="left-posterior-superior",
    directions=None,
    origin=None,
    encoding="raw",
    big=False,
    detached=None,
    line_skip=0,
    byte_skip=0,
    extra="",
    magic="NRRD0004",
):
    """A NRRD with arr in file order (x first). `detached` names a data file beside the header."""
    dims = arr.shape
    order, junk_bytes = ">" if big else "<", max(byte_skip, 0)
    body = arr.astype(arr.dtype.newbyteorder(order)).tobytes(order="F")
    if encoding == "gzip":
        # On gzip `byte skip` counts decoded bytes, so they go inside the stream.
        body, junk_bytes = b"J" * byte_skip + body, 0
        body = gzip.compress(body, 6, mtime=0)
    lines = [magic, f"type: {NRRD_TYPE[np.dtype(arr.dtype)]}", f"dimension: {len(dims)}"]
    lines.append("sizes: " + " ".join(str(d) for d in dims))
    if arr.dtype.itemsize > 1:
        lines.append("endian: " + ("big" if big else "little"))
    lines.append(f"encoding: {encoding}")
    if space is not None:
        lines.append(f"space: {space}")
    if directions is not None:
        lines.append("space directions: " + " ".join(directions))
    if origin is not None:
        lines.append(f"space origin: {origin}")
    if line_skip:
        lines.append(f"line skip: {line_skip}")
    if byte_skip:
        lines.append(f"byte skip: {byte_skip}")
    if detached:
        lines.append(f"data file: {detached}")
    lines.append(extra.rstrip("\n") if extra else "")
    head = ("\n".join(ln for ln in lines if ln != "") + "\n\n").encode()
    if detached:
        (path.parent / detached).write_bytes(b"\n" * line_skip + body)
        path.write_bytes(head)
        return path
    junk = b"# skipped\n" * line_skip + bytes(junk_bytes)
    path.write_bytes(head + junk + body)
    return path


def header(dims=(4, 3, 2, 1), code=15, pix=(0.5, 0.7, 1.3, 1.0), origin=(0.0,) * 4, magic=MAGIC):
    b = struct.pack(">4HH4f", *dims, code, *pix) + b"x" * 80 + bytes(80) + bytes(2)
    b += struct.pack(">2d4d2f2fI", 0.0, 0.0, *origin, 0, 0, 0, 0, magic)
    assert len(b) == 256
    return b


def craft(path, dims, dtype, data=None, **kw):
    n = int(np.prod([max(d, 1) for d in dims]))
    data = np.arange(n).astype(dtype) if data is None else data
    path.write_bytes(
        header(dims, CODE[np.dtype(dtype)], **kw)
        + data.astype(np.dtype(dtype).newbyteorder(">")).tobytes()
    )
    return path
