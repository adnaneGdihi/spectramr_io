"""Reads MRD messages off a byte stream. The bytes are untrusted: every length is checked against
``Limits`` before it is read, and memory grows only as bytes arrive."""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from spectramr_io.mrd_stream import layout as lay
from spectramr_io.mrd_stream import messages as m


class ProtocolError(ValueError):
    """The stream is not a valid MRD session, or exceeds a limit."""


@dataclass(frozen=True)
class Limits:
    """``max_message_bytes`` bounds one payload, ``max_text_bytes`` a text, header or attribute
    string and ``max_session_bytes`` all that one peer may send. ``idle_timeout_s`` bounds one wait
    for bytes, ``message_timeout_s`` one whole message and ``session_timeout_s`` the session."""

    max_message_bytes: int = 256 << 20
    max_text_bytes: int = 16 << 20
    max_session_bytes: int = 4 << 30
    idle_timeout_s: float = 60.0
    message_timeout_s: float = 120.0
    session_timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not value > 0:
                raise ValueError(f"Limits.{name} must be positive, got {value!r}")


class Decoder:
    """``recv(n)`` returns at most ``n`` bytes and ``b""`` at the end of the stream."""

    def __init__(self, recv: Callable[[int], bytes], limits: Limits | None = None) -> None:
        self._recv, self.limits, self.received = recv, limits or Limits(), 0

    def _exact(self, n: int, what: str) -> bytearray:
        if self.received + n > self.limits.max_session_bytes:
            raise ProtocolError(
                f"{what}: the session exceeds {self.limits.max_session_bytes} bytes"
            )
        out = bytearray()
        while len(out) < n:
            chunk = self._recv(min(n - len(out), 1 << 20))
            if not chunk:
                raise ProtocolError(f"{what}: stream ended after {len(out)} of {n} bytes")
            out += chunk
        self.received += n
        return out

    def _sized(self, n: int, bound: int, what: str) -> bytearray:
        if n > bound:
            raise ProtocolError(f"{what}: {n} bytes exceed the limit of {bound}")
        return self._exact(n, what)

    def _string(self, raw: bytearray, what: str) -> str:
        try:
            return bytes(raw).split(b"\0", 1)[0].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"{what} is not UTF-8") from exc

    def _head(self, dtype: np.dtype, what: str) -> np.ndarray:
        return np.frombuffer(self._exact(dtype.itemsize, what), dtype).reshape(())

    def _array(self, dtype: np.dtype, shape: tuple[int, ...], what: str) -> np.ndarray:
        n = dtype.itemsize
        for size in shape:
            n *= size
        raw = self._sized(n, self.limits.max_message_bytes, what)
        return np.frombuffer(raw, dtype).reshape(shape)

    def read(self) -> m.Message | None:
        """The next message, or None when the stream ends between two messages."""
        first = self._recv(2)
        if not first:
            return None
        self.received += len(first)
        raw = bytearray(first)
        if len(raw) < 2:
            raw += self._exact(2 - len(raw), "message identifier")
        (ident,) = struct.unpack("<H", raw)
        if ident == lay.CLOSE:
            return m.Close()
        if ident == lay.CONFIG_FILE:
            name = self._exact(lay.CONFIG_FILE_BYTES, "config file name")
            return m.ConfigFile(self._string(name, "config file name"))
        texts = {lay.CONFIG_TEXT: m.ConfigText, lay.HEADER: m.Header, lay.TEXT: m.Text}
        if ident in texts:
            what = texts[ident].__name__
            (n,) = struct.unpack("<I", self._exact(4, what))
            return texts[ident](
                self._string(self._sized(n, self.limits.max_text_bytes, what), what)
            )
        if ident == lay.ACQUISITION:
            h = self._head(lay.ACQUISITION_DT, "acquisition header")
            ns, td = int(h["number_of_samples"]), int(h["trajectory_dimensions"])
            traj = self._array(np.dtype("<f4"), (ns, td), "trajectory")
            data = self._array(np.dtype("<c8"), (int(h["active_channels"]), ns), "acquisition")
            return m.Acquisition(h, data, traj)
        if ident == lay.IMAGE:
            return self._image()
        if ident == lay.WAVEFORM:
            h = self._head(lay.WAVEFORM_DT, "waveform header")
            shape = (int(h["channels"]), int(h["number_of_samples"]))
            return m.Waveform(h, self._array(np.dtype("<u4"), shape, "waveform"))
        raise ProtocolError(f"unknown MRD message identifier {ident}")

    def _image(self) -> m.Image:
        h = self._head(lay.IMAGE_DT, "image header")
        dtype = lay.IMAGE_DTYPES.get(int(h["data_type"]))
        if dtype is None:
            raise ProtocolError(f"unknown MRD image data type {int(h['data_type'])}")
        (n,) = struct.unpack("<Q", self._exact(8, "image attribute length"))
        attr = self._sized(n, self.limits.max_text_bytes, "image attributes")
        x, y, z = (int(v) for v in h["matrix_size"])
        data = self._array(dtype, (int(h["channels"]), z, y, x), "image")
        return m.Image(h, data, self._string(attr, "image attributes"))
