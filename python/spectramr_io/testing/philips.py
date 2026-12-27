"""Writes synthetic Philips raw exports (``.list``/``.data``) for tests.

No ``.list`` file of a scanner is available: the columns and the general-information lines follow
the description in the file format's own comment header, as published with PhilipsDataList.jl (MIT).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMAGING = "typ mix dyn card echo loca chan extr1 extr2 ky kz n.a. aver sign rf grad enc rtop rr size offset"
SPECTROSCOPY = (
    "typ mix dyn card echo loca chan extr1 extr2 kx ky kz aver sign rf grad enc rtop rr size offset"
)
GENERAL = (
    (0, 0, 0, "number of coil channels", "2"),
    (0, 0, 0, "kx_range", "-8 7"),
    (0, 0, 0, "ky_range", "-4 3"),
    (0, 0, 0, "kx_oversample_factor", "2.0000"),
)


@dataclass
class Vectors:
    """The vectors of one line: ``data`` is ``(channels, samples)``, ``labels`` name the columns."""

    data: np.ndarray
    typ: str = "STD"
    channels: Sequence[int] | None = None
    labels: dict = field(default_factory=dict)


def list_text(rows: Sequence[dict], *, columns: str = IMAGING, general=GENERAL) -> str:
    """The text of a ``.list`` file; a label a row leaves out is 0 (``sign`` 1)."""
    names = columns.split()
    out = ["# === DATA DESCRIPTION FILE ===", "#", "# Gyroscan SW release : 5.7-1", "#"]
    out += [f".    {a}    {b}    {c}  {name:<35}: {value}" for a, b, c, name, value in general]
    out += ["#", "# typ = type of the vector", "# === START OF DATA VECTOR INDEX ===", "#"]
    out += ["# " + " ".join(names)]
    for row in rows:
        base = {"sign": 1, **row}
        out.append("  " + " ".join(f"{base.get(n, 0)!s:>5}" for n in names))
    return "\n".join([*out, "#", "# === END OF DATA DESCRIPTION FILE ==="]) + "\n"


def write_list_data(stem, lines: Sequence[Vectors], **kw) -> Path:
    """``<stem>.list`` and ``<stem>.data``; returns the ``.list`` path."""
    stem = Path(stem)
    rows, blob = [], bytearray()
    for ln in lines:
        channels = ln.channels if ln.channels is not None else range(len(ln.data))
        for chan, v in zip(channels, ln.data, strict=True):
            raw = v.astype("<c8").tobytes()
            rows.append(
                {"typ": ln.typ, "chan": chan, "size": len(raw), "offset": len(blob), **ln.labels}
            )
            blob += raw
    stem.with_suffix(".list").write_text(list_text(rows, **kw), encoding="ascii")
    stem.with_suffix(".data").write_bytes(bytes(blob))
    return stem.with_suffix(".list")
