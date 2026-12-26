"""The messages of an MRD session as records, and their bytes."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from spectramr_io.mrd_stream import layout as lay


@dataclass
class ConfigFile:
    """The name of a configuration the server holds."""

    name: str


@dataclass
class ConfigText:
    text: str


@dataclass
class Header:
    """The ISMRMRD XML header; ``spectramr_io._native.ismrmrd_header`` reads its fields."""

    xml: str


@dataclass
class Text:
    text: str


@dataclass
class Close:
    pass


@dataclass
class Acquisition:
    """``head`` is one ``layout.ACQUISITION_DT`` record, ``data`` ``(channel, sample)``
    complex64 and ``traj`` ``(sample, trajectory_dimensions)`` float32."""

    head: np.ndarray
    data: np.ndarray
    traj: np.ndarray


@dataclass
class Image:
    """``head`` is one ``layout.IMAGE_DT`` record, ``data`` ``(channel, z, y, x)``."""

    head: np.ndarray
    data: np.ndarray
    attributes: str = ""


@dataclass
class Waveform:
    """``head`` is one ``layout.WAVEFORM_DT`` record, ``data`` ``(channel, sample)`` uint32."""

    head: np.ndarray
    data: np.ndarray


Message = ConfigFile | ConfigText | Header | Text | Close | Acquisition | Image | Waveform


def acquisition(data: np.ndarray, traj: np.ndarray | None = None, **fields: object) -> Acquisition:
    """An acquisition of ``data`` ``(channel, sample)``; ``fields`` name header fields, and the
    encoding counters (``kspace_encode_step_1``, ``slice``, ...) may be named directly."""
    data = np.ascontiguousarray(data, "<c8")
    if data.ndim != 2:
        raise ValueError(f"acquisition data must be (channel, sample), got shape {data.shape}")
    nc, ns = data.shape
    traj = np.zeros((ns, 0), "<f4") if traj is None else np.ascontiguousarray(traj, "<f4")
    head = np.zeros((), lay.ACQUISITION_DT)
    head["version"], head["number_of_samples"], head["active_channels"] = 1, ns, nc
    head["available_channels"], head["center_sample"] = nc, ns // 2
    head["trajectory_dimensions"] = traj.shape[1]
    if nc > 1024:
        raise IndexError(f"acquisition data has {nc} channels; the channel mask holds 1024")
    head["channel_mask"] = np.packbits(np.arange(1024) < nc, bitorder="little").view("<u8")
    _set(head, fields)
    return Acquisition(head, data, traj)


def image(data: np.ndarray, attributes: str = "", **fields: object) -> Image:
    """An image of ``data`` ``(y, x)``, ``(z, y, x)`` or ``(channel, z, y, x)``."""
    data = np.asarray(data)
    if not 2 <= data.ndim <= 4:
        raise ValueError(f"image data must have 2 to 4 axes, got shape {data.shape}")
    data = data.reshape((1,) * (4 - data.ndim) + data.shape)
    data = np.ascontiguousarray(data, data.dtype.newbyteorder("<"))
    head = np.zeros((), lay.IMAGE_DT)
    head["version"], head["data_type"] = 1, lay.data_type_of(data.dtype)
    head["channels"], head["matrix_size"] = data.shape[0], data.shape[:0:-1]
    head["image_type"] = lay.COMPLEX if data.dtype.kind == "c" else lay.MAGNITUDE
    _set(head, fields)
    return Image(head, data, attributes)


def _set(head: np.ndarray, fields: dict) -> None:
    for name, value in fields.items():
        if name in head.dtype.names:
            head[name] = value
        elif "idx" in head.dtype.names and name in lay.IDX_DT.names:
            head["idx"][name] = value
        else:
            raise ValueError(f"unknown MRD header field {name!r}")


def _text(ident: int, text: str) -> list[bytes]:
    raw = text.encode("utf-8") + b"\0"
    return [struct.pack("<HI", ident, len(raw)), raw]


def _shape(msg: Acquisition | Image | Waveform, want: tuple, dtype: np.dtype) -> bytes:
    if msg.data.shape != want or msg.data.dtype != dtype:
        raise ValueError(
            f"{type(msg).__name__}: data {msg.data.dtype}{msg.data.shape} differs from the "
            f"header's {dtype}{want}"
        )
    return msg.data.tobytes()


def encode(msg: Message) -> list[bytes]:
    """The bytes of ``msg``, identifier first, as parts to send in order."""
    if isinstance(msg, Close):
        return [struct.pack("<H", lay.CLOSE)]
    if isinstance(msg, ConfigFile):
        raw = msg.name.encode("utf-8")
        if len(raw) >= lay.CONFIG_FILE_BYTES:
            raise ValueError(f"config file name is over {lay.CONFIG_FILE_BYTES - 1} bytes")
        return [struct.pack(f"<H{lay.CONFIG_FILE_BYTES}s", lay.CONFIG_FILE, raw)]
    if isinstance(msg, ConfigText):
        return _text(lay.CONFIG_TEXT, msg.text)
    if isinstance(msg, Header):
        return _text(lay.HEADER, msg.xml)
    if isinstance(msg, Text):
        return _text(lay.TEXT, msg.text)
    if isinstance(msg, Acquisition):
        h = msg.head
        ns, td = int(h["number_of_samples"]), int(h["trajectory_dimensions"])
        data = _shape(msg, (int(h["active_channels"]), ns), np.dtype("<c8"))
        if msg.traj.shape != (ns, td) or msg.traj.dtype != np.dtype("<f4"):
            raise ValueError(f"Acquisition: traj {msg.traj.shape} differs from ({ns}, {td})")
        return [struct.pack("<H", lay.ACQUISITION), h.tobytes(), msg.traj.tobytes(), data]
    if isinstance(msg, Image):
        h = msg.head.copy()
        x, y, z = (int(n) for n in h["matrix_size"])
        dtype = lay.IMAGE_DTYPES.get(int(h["data_type"]))
        if dtype is None:
            raise ValueError(f"unknown MRD image data type {int(h['data_type'])}")
        data = _shape(msg, (int(h["channels"]), z, y, x), dtype)
        attr = msg.attributes.encode("utf-8")
        h["attribute_string_len"] = len(attr)
        head = struct.pack("<H", lay.IMAGE) + h.tobytes()
        return [head, struct.pack("<Q", len(attr)), attr, data]
    if isinstance(msg, Waveform):
        h = msg.head
        want = (int(h["channels"]), int(h["number_of_samples"]))
        data = _shape(msg, want, np.dtype("<u4"))
        return [struct.pack("<H", lay.WAVEFORM), h.tobytes(), data]
    raise TypeError(f"not an MRD message: {type(msg).__name__}")
