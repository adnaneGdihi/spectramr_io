"""Writes synthetic Bruker ParaVision experiments for the tests of the ParaVision readers.

No scanner file is available. The records have the names, declared sizes and line wrapping that
ParaVision writes, and the binary layouts follow the documented ones: a scan is ``channels`` blocks
of interleaved (real, imaginary) numbers, padded to 1024 bytes in the standard ``fid`` format.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

RAW_TYPES = {
    "GO_16BIT_SGN_INT": "i2",
    "GO_32BIT_SGN_INT": "i4",
    "GO_32BIT_FLOAT": "f4",
}
PIXEL_TYPES = {
    "_8BIT_UNSGN_INT": "u1",
    "_16BIT_SGN_INT": "i2",
    "_32BIT_SGN_INT": "i4",
    "_32BIT_FLOAT": "f4",
}


class Raw(str):
    """A record's text exactly as given, size bracket included."""


def _record(key: str, value) -> str:
    if isinstance(value, Raw):
        return f"##${key}={value}"
    if isinstance(value, (list, tuple, np.ndarray)):
        a = np.asarray(value)
        lines, line = [], ""
        for word in (str(v) for v in a.reshape(-1).tolist()):
            if len(line) + len(word) + 1 > 78:
                lines.append(line)
                line = ""
            line += word + " "
        body = "\n".join([*lines, line.rstrip()])
        return f"##${key}=( {', '.join(map(str, a.shape))} )\n{body}"
    return f"##${key}={value}"


def write_params(path, records: dict) -> None:
    """A JCAMP-DX parameter file; a record whose value is ``None`` is left out."""
    lines = ["##TITLE=Parameter List, synthetic", "##JCAMPDX=4.24", "$$ written by a test"]
    lines += [_record(k, v) for k, v in records.items() if v is not None]
    Path(path).write_text("\n".join([*lines, "##END="]) + "\n", encoding="utf-8")


def _numbers(data: np.ndarray, dtype: str, big: bool) -> np.ndarray:
    pairs = np.stack([data.real, data.imag], axis=-1).reshape(len(data), -1)
    return pairs.astype((">" if big else "<") + dtype)


def write_fid(
    folder, data, *, kind="GO_32BIT_SGN_INT", big=False, padded=True, acqp=None, method=None
) -> Path:
    """An experiment with a ``fid`` of ``data``, complex ``[line, channel, sample]``.

    ``acqp`` and ``method`` add or replace records; the defaults describe a 2-D scan of one slice.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lines, channels, samples = data.shape
    base = {
        "ACQ_sw_version": Raw("( 65 )\n<PV 6.0.1>"),
        "ACQ_dim": 2,
        "ACQ_dim_desc": Raw("( 2 )\nSpatial Spatial"),
        "ACQ_size": [2 * samples, lines],
        "NI": 1,
        "NR": 1,
        "BYTORDA": "big" if big else "little",
        "GO_raw_data_format": kind,
        "GO_block_size": "Standard_KBlock_Format" if padded else "continuous",
    }
    write_params(folder / "acqp", {**base, **(acqp or {})})
    write_params(folder / "method", {"PVM_EncNReceivers": channels, **(method or {})})
    raw = _numbers(data, RAW_TYPES[kind], big)
    pad = -raw.shape[1] * raw.itemsize % 1024 if padded else 0
    with open(folder / "fid", "wb") as f:
        for scan in raw:
            f.write(scan.tobytes() + bytes(pad))
    return folder / "fid"


def write_rawdata(folder, data, *, store="STORE_32bit_signed", acqp=None, method=None) -> Path:
    """A ParaVision 360 experiment with a ``rawdata.job0`` of ``data`` ``[line, channel, sample]``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lines, channels, samples = data.shape
    select = " ".join(["Yes"] * channels + ["No"] * 2)
    base = {
        "ACQ_sw_version": Raw("( 65 )\n<PV-360.3.6>"),
        "ACQ_dim": 2,
        "NI": 1,
        "NR": 1,
        "BYTORDA": "little",
        "ACQ_word_size": "_32_BIT",
        "ACQ_jobs": Raw(f"( 1 )\n({2 * samples}, 1, 0, {lines}, 101, 50000, {lines}, 1, <job0>)"),
        "ACQ_ScanPipeJobSettings": Raw(f"( 1 )\n(STORE_job, {store}, 0)"),
        "ACQ_ReceiverSelectPerChan": Raw(f"( 1, {channels + 2} )\n{select}"),
    }
    write_params(folder / "acqp", {**base, **(acqp or {})})
    write_params(folder / "method", method or {"PVM_EncNReceivers": channels})
    dtype = {"STORE_32bit_signed": "i4", "STORE_64bit_float": "f8"}[store]
    (folder / "rawdata.job0").write_bytes(_numbers(data, dtype, False).tobytes())
    return folder / "rawdata.job0"


def write_2dseq(
    folder, data, *, kind="_16BIT_SGN_INT", big=False, slope=1.0, offset=0.0, visu=None
):
    """``pdata/1/2dseq`` of ``data`` ``[x, y, (z,) frame]`` with its ``visu_pars``; returns the path."""
    out = Path(folder) / "pdata" / "1"
    out.mkdir(parents=True, exist_ok=True)
    size, frames = data.shape[:-1], data.shape[-1]
    base = {
        "VisuCreatorVersion": Raw("( 65 )\n<6.0.1>"),
        "VisuCoreFrameCount": frames,
        "VisuCoreDim": len(size),
        "VisuCoreSize": list(size),
        "VisuCoreDimDesc": Raw(f"( {len(size)} )\n" + " ".join(["spatial"] * len(size))),
        "VisuCoreDataSlope": np.broadcast_to(slope, frames),
        "VisuCoreDataOffs": np.broadcast_to(offset, frames),
        "VisuCoreWordType": kind,
        "VisuCoreByteOrder": "bigEndian" if big else "littleEndian",
    }
    write_params(out / "visu_pars", {**base, **(visu or {})})
    dtype = (">" if big else "<") + PIXEL_TYPES[kind]
    (out / "2dseq").write_bytes(data.astype(dtype).tobytes(order="F"))
    return out / "2dseq"
