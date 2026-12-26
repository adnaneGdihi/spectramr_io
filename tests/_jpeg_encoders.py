"""Test encoders of lossless JPEG (ITU-T T.81 process 14) and JPEG-LS (ITU-T T.87) images.

Written from the recommendations, sample by sample and slow, so that the decoders are tested on
predictors, precisions and contents no installed encoder offers. GDCM (through SimpleITK) reads
their output in ``test_dicom_compressed.py``, which keeps an error here from hiding one there.
"""

from __future__ import annotations

import struct

import numpy as np


class _Bits:
    """Most significant bit first; after 0xFF, a stuffed zero byte (JPEG) or zero bit (JPEG-LS)."""

    def __init__(self, ls: bool) -> None:
        self.ls, self.out, self.acc, self.n = ls, bytearray(), 0, 0

    def put(self, value: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            self.acc = (self.acc << 1) | ((value >> i) & 1)
            self.n += 1
            full = 7 if self.ls and self.out[-1:] == b"\xff" else 8
            if self.n == full:
                self.out.append(self.acc)
                self.acc = self.n = 0
                if not self.ls and self.out[-1] == 0xFF:
                    self.out.append(0)

    def done(self) -> bytes:
        while self.n:
            self.put(0 if self.ls else 1, 1)
        if self.ls and self.out[-1:] == b"\xff":
            self.out.append(0)
        return bytes(self.out)


def _marker(code: int, body: bytes) -> bytes:
    return struct.pack(">BBH", 0xFF, code, len(body) + 2) + body


def jpeg_lossless(x: np.ndarray, precision: int, predictor: int = 1) -> bytes:
    """One SOF3 frame of ``x``, with a 5-bit code for each of the 17 difference categories."""
    rows, cols = x.shape
    v = x.astype(int).tolist()
    bits = _Bits(ls=False)
    for r in range(rows):
        for c in range(cols):
            a = v[r][c - 1] if c else 0
            b = v[r - 1][c] if r else 0
            d = v[r - 1][c - 1] if r and c else 0
            if r == 0:
                p = a if c else 1 << (precision - 1)
            elif c == 0:
                p = b
            else:
                p = (a, b, d, a + b - d, a + ((b - d) >> 1), b + ((a - d) >> 1), (a + b) >> 1)[
                    predictor - 1
                ]
            e = (v[r][c] - p + 32767) % 65536 - 32767  # -32767..32768
            size = abs(e).bit_length()
            bits.put(size, 5)
            if size < 16:
                bits.put(e if e > 0 else e + (1 << size) - 1, size)
    table = bytes([0, 0, 0, 0, 0, 17, *[0] * 11, *range(17)])
    return (
        b"\xff\xd8"
        + _marker(0xC3, struct.pack(">BHHBBBB", precision, rows, cols, 1, 1, 0x11, 0))
        + _marker(0xC4, table)
        + _marker(0xDA, bytes([1, 1, 0, predictor, 0, 0]))
        + bits.done()
        + b"\xff\xd9"
    )


_J = [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4 + [4, 4, 5, 5, 6, 6, 7, 7, *range(8, 16)]


class _LS:
    def __init__(self, maxval: int, t: tuple[int, int, int], reset: int) -> None:
        self.maxval, self.t, self.reset = maxval, t, reset
        self.range = maxval + 1
        self.qbpp = maxval.bit_length()
        bpp = max(2, self.qbpp)
        self.limit = 2 * (bpp + max(8, bpp))
        start = max(2, (self.range + 32) // 64)
        self.a = [start] * 367
        self.b, self.c, self.n = [0] * 367, [0] * 367, [1] * 367
        self.bits, self.run_index = _Bits(ls=True), 0

    def golomb(self, k: int, m: int, limit: int) -> None:
        high = m >> k
        if high < limit - self.qbpp - 1:
            self.bits.put(1, high + 1)
            self.bits.put(m & ((1 << k) - 1), k)
        else:
            self.bits.put(1, limit - self.qbpp)
            self.bits.put(m - 1, self.qbpp)

    def modulo(self, e: int) -> int:
        e %= self.range
        return e - self.range if e >= (self.range + 1) // 2 else e

    def quantise(self, d: int) -> int:
        q = (d != 0) + sum(abs(d) >= t for t in self.t)
        return -q if d < 0 else q

    def halve(self, i: int) -> None:
        if self.n[i] == self.reset:
            self.a[i], self.b[i], self.n[i] = self.a[i] >> 1, self.b[i] >> 1, self.n[i] >> 1
        self.n[i] += 1

    def order(self, i: int, a: int) -> int:
        k = 0
        while self.n[i] << k < a:
            k += 1
        return k

    def regular(self, q: int, x: int, a: int, b: int, c: int) -> None:
        sign, i = (-1, -q) if q < 0 else (1, q)
        p = min(a, b) if c >= max(a, b) else max(a, b) if c <= min(a, b) else a + b - c
        p = min(max(p + sign * self.c[i], 0), self.maxval)
        e = self.modulo(sign * (x - p))
        k = self.order(i, self.a[i])
        flip = k == 0 and 2 * self.b[i] <= -self.n[i]
        m = -e - 1 if flip else e
        self.golomb(k, 2 * m if m >= 0 else -2 * m - 1, self.limit)
        self.b[i] += e
        self.a[i] += abs(e)
        self.halve(i)
        n = self.n[i]
        if self.b[i] <= -n:
            self.b[i] = max(self.b[i] + n, 1 - n)
            self.c[i] = max(self.c[i] - 1, -128)
        elif self.b[i] > 0:
            self.b[i] = min(self.b[i] - n, 0)
            self.c[i] = min(self.c[i] + 1, 127)

    def interruption(self, x: int, a: int, b: int) -> None:
        same = int(a == b)
        i = 365 + same
        e = self.modulo((x - b) * (-1 if a > b else 1))
        k = self.order(i, self.a[i] + (self.n[i] >> 1 if same else 0))
        few = k == 0 and 2 * self.b[i] < self.n[i]
        m = 2 * abs(e) - same - int(few if e > 0 else e < 0 and not few)
        self.golomb(k, m, self.limit - _J[self.run_index] - 1)
        self.b[i] += e < 0
        self.a[i] += (m + 1 - same) >> 1
        self.halve(i)

    def line(self, prev: list[int], cur: list[int], cols: int) -> None:
        i = 1
        while i <= cols:
            a, b, c, d = cur[i - 1], prev[i], prev[i - 1], prev[i + 1]
            if not a == b == c == d:
                q = 81 * self.quantise(d - b) + 9 * self.quantise(b - c) + self.quantise(c - a)
                self.regular(q, cur[i], a, b, c)
                i += 1
                continue
            n = 0
            while i + n <= cols and cur[i + n] == a:
                n += 1
            i += n
            while n >= 1 << _J[self.run_index]:
                self.bits.put(1, 1)
                n -= 1 << _J[self.run_index]
                self.run_index = min(self.run_index + 1, 31)
            if i > cols:
                if n:
                    self.bits.put(1, 1)
                return
            self.bits.put(0, 1)
            self.bits.put(n, _J[self.run_index])
            self.interruption(cur[i], a, prev[i])
            self.run_index = max(self.run_index - 1, 0)
            i += 1


def _thresholds(maxval: int) -> tuple[int, int, int]:
    def clamp(i: int, low: int) -> int:
        return low if i > maxval or i < low else i

    if maxval >= 128:
        f = (min(maxval, 4095) + 128) // 256
        want = (f + 2, 4 * f + 3, 17 * f + 4)
    else:
        f = 256 // (maxval + 1)
        want = (max(2, 3 // f), max(3, 7 // f), max(4, 21 // f))
    t1 = clamp(want[0], 1)
    t2 = clamp(want[1], t1)
    return t1, t2, clamp(want[2], t2)


def jpeg_ls(x: np.ndarray, precision: int, preset: tuple[int, ...] | None = None) -> bytes:
    """One lossless JPEG-LS frame; ``preset`` is an LSE ``(MAXVAL, T1, T2, T3, RESET)``."""
    rows, cols = x.shape
    maxval = (1 << precision) - 1
    lse = b""
    t, reset = _thresholds(maxval), 64
    if preset is not None:
        maxval, *t, reset = preset
        lse = _marker(0xF8, struct.pack(">B5H", 1, *preset))
    s = _LS(maxval, tuple(t), reset)
    prev = [0] * (cols + 2)
    for row in x.astype(int).tolist():
        prev[cols + 1] = prev[cols]
        cur = [prev[1], *row, 0]
        s.line(prev, cur, cols)
        prev = cur
    return (
        b"\xff\xd8"
        + _marker(0xF7, struct.pack(">BHHBBBB", precision, rows, cols, 1, 1, 0x11, 0))
        + lse
        + _marker(0xDA, bytes([1, 1, 0, 0, 0, 0]))
        + s.bits.done()
        + b"\xff\xd9"
    )
