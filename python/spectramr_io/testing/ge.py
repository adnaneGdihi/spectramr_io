"""Writes synthetic GE P-files for the tests of the P-file reader.

No scanner file is available. The header fields sit where the Vespa project's field lists (BSD)
put them, computed here by summing the field sizes, so the test does not share the reader's table.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_COMMON = [
    ("npasses", "h"),
    ("", "2x"),
    ("nslices", "h"),
    ("nechoes", "h"),
    ("navs", "h"),
    ("nframes", "h"),
    ("", "4x"),
    ("frame_size", "H"),
    ("point_size", "h"),
    ("", "18x"),
    ("da_xres", "h"),
    ("da_yres", "h"),
]
_DATES = [("", "10s8s10sh10xh6x")]
_USER = [("dab", "8h"), ("", "20f72x"), ("spectral_width", "f")]
OLD = [
    ("rev", "f"),
    ("", "12x"),
    *_DATES,
    *_COMMON,
    ("", "94x"),
    *_USER,
    ("", "4h3f32xI560xI8x29f352x"),
    ("off_data", "i"),
]
NEW = [
    ("rev", "f"),
    ("off_data", "i"),
    ("", "12i36x"),
    *_DATES,
    *_COMMON,
    ("", "82x"),
    *_USER,
    ("", "4h3f32xI432xI8x29f488xq1652x"),
    ("nslices32", "i"),
]


def _place(layout) -> dict[str, tuple[int, str]]:
    out, at = {}, 0
    for name, fmt in layout:
        if name:
            out[name] = (at, fmt)
        at += struct.calcsize("<" + fmt)
    return out


def write_pfile(path, data, *, revision=27.0, point_size=4, first_receiver=0, size=20000, **fields):
    """A P-file of ``data``, complex ``[slice, echo, frame, channel, sample]``; returns the path.

    Baseline frames are written as -1. ``fields`` overwrite header fields after the defaults.
    """
    slices, echoes, frames, channels, samples = data.shape
    where = _place(OLD if revision < 26 else NEW)
    receivers = (first_receiver, first_receiver + channels - 1, 0, 0, 0, 0, 0, 0)
    values = {
        "rev": revision,
        "off_data": size,
        "npasses": 1,
        "nslices": slices,
        "nechoes": echoes,
        "nframes": frames,
        "frame_size": samples,
        "point_size": point_size,
        "dab": receivers,
        "spectral_width": 62500.0,
    }
    if revision >= 28.002:
        values |= {"nslices": -7, "nslices32": slices}
    head = bytearray(size)
    for name, value in {**values, **fields}.items():
        at, fmt = where[name]
        struct.pack_into("<" + fmt, head, at, *(value if isinstance(value, tuple) else (value,)))
    full = np.full((channels, slices, echoes, frames + 1, samples, 2), -1, f"<i{point_size}")
    stored = np.moveaxis(data, 3, 0)
    full[:, :, :, 1:, :, 0] = stored.real
    full[:, :, :, 1:, :, 1] = stored.imag
    Path(path).write_bytes(bytes(head) + full.tobytes())
    return Path(path)
