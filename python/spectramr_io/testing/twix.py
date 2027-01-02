"""Writes synthetic Siemens TWIX (.dat) files for the tests of the TWIX readers, here and in spectraMR.

No real scanner file is available, so the byte layouts follow twixtools (`mdh_def.py`,
`helpers.py`, `twixtools.py`), the oracle the tests compare against. A VD/VE file is a multiraid
table followed by measurements, each a header and lines; a VB file is one measurement whose lines
are per-channel MDHs. Flags are given by name and set EvalInfoMask bits (twixtools `mask_id`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

BIT = {
    "acqend": 0,
    "rtfeedback": 1,
    "sync": 5,
    "lastscan": 11,
    "phascor": 21,
    "patref": 22,
    "patref_image": 23,
    "noise": 25,
    "other": 60,
}
VD_HEAD, VD_CHAN, VB_HEAD = 192, 32, 128
PROTOCOL = {
    "base_resolution": 128,
    "readout_fov": 220.0,
    "phase_fov": 220.0,
    "tr_us": 500000,
    "te_us": 4000,
    "flip_deg": 15.0,
    "field_strength": 2.89362,
}


@dataclass
class Line:
    """One readout. `data` is (channels, samples) complex; `flags` names EvalInfoMask bits."""

    flags: tuple = ()
    data: np.ndarray | None = None
    ids: tuple | None = None
    counters: tuple = (0,) * 14
    scan_counter: int = 1
    stamp: int = 0
    payload: int = 64  # sync lines: trailing bytes (twixtools needs a 60-byte SeqData header)
    seq: bytes | None = None  # sync lines: the trailing bytes themselves, see `pmu_data`
    dma: int | None = None  # overrides the computed FlagsAndDMALength (corrupt-input cases)


PMU_MAGIC = {
    name: 0x01010000 + (k << 16)
    for k, name in enumerate(("ECG1", "ECG2", "ECG3", "ECG4", "PULS", "RESP", "EXT1", "EXT2"))
}


def pmu_data(time, duration, channels, *, name="PMUData", number=0, pad=4) -> bytes:
    """The bytes of a `PMUData` sync line. `channels` lists
    `(name or magic, period, values, marks)`; `duration` and the periods are in 0.1 ms."""
    body = struct.pack("<4I", 0, time, number, duration)
    for magic, period, values, marks in channels:
        body += struct.pack("<II", PMU_MAGIC.get(magic, magic), period)
        body += np.column_stack([values, marks]).astype("<u2").tobytes()
    body += struct.pack("<I", 0x01FF0000)
    return struct.pack("<I52sI", len(body), name.encode(), 0) + body + bytes(pad)


def _mask(flags) -> int:
    m = 0
    for name in flags:
        m |= 1 << BIT[name]
    return m


def _put(buf: bytearray, at: int, fmt: str, *values) -> None:
    buf[at : at + struct.calcsize(fmt)] = struct.pack("<" + fmt, *values)


def _line_len(fmt: str, ncha: int, ncol: int) -> int:
    if fmt == "vd":
        return VD_HEAD + ncha * (VD_CHAN + 8 * ncol)
    return ncha * (VB_HEAD + 8 * ncol)


def _samples(data: np.ndarray) -> bytes:
    return np.ascontiguousarray(data).astype("<c8").tobytes()


def _line_bytes(fmt: str, ln: Line) -> bytes:
    mask = _mask(ln.flags)
    head = VD_HEAD if fmt == "vd" else VB_HEAD
    if "acqend" in ln.flags:
        buf = bytearray(head)
        _put(buf, 0, "I", head)
        _put(buf, 40 if fmt == "vd" else 20, "Q", mask)
        return bytes(buf)
    if "sync" in ln.flags:
        seq = bytes(ln.payload) if ln.seq is None else ln.seq
        total = head + len(seq)
        buf = bytearray(head)
        _put(buf, 0, "I", ln.dma if ln.dma is not None else total)
        _put(buf, 12, "I", ln.stamp)
        _put(buf, 40 if fmt == "vd" else 20, "Q", mask)
        return bytes(buf) + seq
    data = np.zeros((1, 0), np.complex64) if ln.data is None else np.asarray(ln.data)
    ncha, ncol = data.shape
    ids = ln.ids if ln.ids is not None else tuple(range(ncha))
    total = _line_len(fmt, ncha, ncol)
    dma = ln.dma if ln.dma is not None else total
    if fmt == "vd":
        buf = bytearray(VD_HEAD)
        _put(buf, 0, "I", dma)
        _put(buf, 8, "I", ln.scan_counter)
        _put(buf, 12, "I", ln.stamp)
        _put(buf, 40, "Q", mask)
        _put(buf, 48, "HH", ncol, ncha)
        _put(buf, 52, "14H", *ln.counters)
        out = bytearray(buf)
        for j in range(ncha):
            ch = bytearray(VD_CHAN)
            _put(ch, 0, "I", 8 * ncol + VD_CHAN)
            _put(ch, 8, "I", ln.scan_counter)
            _put(ch, 24, "H", ids[j])
            out += ch + _samples(data[j : j + 1])
        return bytes(out)
    out = bytearray()
    for j in range(ncha):
        blk = bytearray(VB_HEAD)
        _put(blk, 0, "I", dma)
        _put(blk, 8, "I", ln.scan_counter)
        _put(blk, 12, "I", ln.stamp)
        _put(blk, 20, "Q", mask)
        _put(blk, 28, "HH", ncol, ncha)
        _put(blk, 32, "14H", *ln.counters)
        _put(blk, 124, "H", ids[j])
        out += blk + _samples(data[j : j + 1])
    return bytes(out)


def _buffers(protocol: dict) -> bytes:
    p = {**PROTOCOL, **(protocol or {})}
    ascconv = (
        "### ASCCONV BEGIN ###\n"
        f"sKSpace.lBaseResolution = {p['base_resolution']}\n"
        f"sSliceArray.asSlice[0].dReadoutFOV = {p['readout_fov']}\n"
        f"sSliceArray.asSlice[0].dPhaseFOV = {p['phase_fov']}\n"
        f"alTR[0] = {p['tr_us']}\n"
        f"alTE[0] = {p['te_us']}\n"
        f"adFlipAngleDegree[0] = {p['flip_deg']}\n"
        f"sProtConsistencyInfo.flNominalB0 = {p['field_strength']}\n"
        "### ASCCONV END ###\n"
    ).encode()
    filler = b"<XProtocol> " + b"x" * 10240
    parts = [("Config", b"<Param> config\n"), ("Dicom", filler), ("MeasYaps", ascconv)]
    out = b""
    for name, text in parts:
        out += name.encode() + b"\0" + struct.pack("<I", len(text)) + text
    return struct.pack("<II", 8 + len(out), len(parts)) + out


def _measurement(lines: list[Line], fmt: str, protocol: dict | None) -> bytes:
    header = _buffers(protocol)
    body = b"".join(_line_bytes(fmt, ln) for ln in lines)
    return header + body


def write_twix(path, measurements, *, vd: bool = True, protocol: dict | None = None) -> None:
    """A VD/VE file of `measurements` (lists of Line), or with `vd=False` a single VB measurement."""
    fmt = "vd" if vd else "vb"
    blobs = [_measurement(m, fmt, protocol) for m in measurements]
    if vd:
        count = len(blobs)
        table = struct.pack("<II", 8, count)
        offs = []
        pos = 8 + 152 * count
        for b in blobs:
            offs.append(pos)
            pos += len(b)
        for k, b in enumerate(blobs):
            table += struct.pack("<II", 1000 + k, k) + struct.pack("<QQ", offs[k], len(b))
            table += b"\0" * 128
        data = table + b"".join(blobs)
    else:
        if len(blobs) != 1:
            raise ValueError("a VB file holds one measurement")
        data = blobs[0]
    with open(path, "wb") as f:
        f.write(data)


def imaging(ncha: int, ncol: int, *, seed: int, **kw) -> Line:
    """An imaging line of random complex samples."""
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((ncha, ncol)) + 1j * rng.standard_normal((ncha, ncol))).astype(
        np.complex64
    )
    kw.setdefault("scan_counter", seed + 1)
    kw.setdefault("counters", tuple(int(v) for v in rng.integers(0, 60000, 14)))
    kw.setdefault("stamp", 1000 + seed)
    return Line(data=data, **kw)
