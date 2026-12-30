"""The blocks of a Pulseq file: slice-selective pulses, gradients and readouts on the
10 us raster within the gradient limits, rendered as signed 1.5.0 text.

Areas are gradient moments in cycles/m, times in us. ``x`` is the readout, ``y`` the phase-encode and
``z`` the slice axis; sample ``nx // 2`` of a readout is its echo, row ``ny // 2`` is ky = 0.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
from typing import Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.rf_design import RFPulse
from spectramr_io.sequence_geometry import Geometry
from spectramr_io.sequence_options import RASTER, raster, up

__all__ = ["Geometry", "Writer", "slot_of", "until", "windowed_sinc"]

#: Time-bandwidth product of the Hamming-windowed sinc pulses, as in ``write_spin_echo``.
TBW = 4.0
#: Use letters of the format (excitation, refocusing, inversion, saturation, preparation, other, undefined) and
#: the pulse of the writer that each plays.
_SLOTS = {"e": "e", "r": "r", "i": "i", "s": "e", "p": "e", "o": "e", "u": "e"}


def windowed_sinc(v: float) -> float:
    """The pulse of the writers at the share ``v`` of its length from its centre: a sinc of :data:`TBW`
    under a Hamming window."""
    x = math.pi * TBW * v
    return (math.sin(x) / x if v else 1.0) * (0.54 + 0.46 * math.cos(2 * math.pi * v))


def slot_of(use: str) -> str:
    """The pulse of a :class:`Writer` that a use letter of the file format plays."""
    if use not in _SLOTS:
        raise ValueError(f"unknown use {use!r} of a pulse; known: {sorted(_SLOTS)}")
    return _SLOTS[use]


class Writer:
    """Collects blocks; :meth:`text` renders them."""

    def __init__(self, g: Geometry) -> None:
        self.g = g
        self.time = 0
        self.rf_us = raster("pulse_ms", g.pulse_ms)
        self.rows = g.rows()
        #: The designed pulse of each use, or None for the sinc.
        self.pulses = {"e": g.excitation, "r": g.refocusing, "i": g.inversion}
        #: Gradients played between an excitation of ``gradient_echo`` and its prephaser.
        self.after_excitation: Callable[[], None] = lambda: None
        self._blocks: list[tuple[int, int, tuple[int, int, int], int, int]] = []
        self._rf: dict[str, int] = {}
        #: Trapezoids and sampled gradients share their ids.
        self._grads: dict[tuple[str, str], int] = {}
        n = self.rf_us
        sinc = [windowed_sinc((i + 0.5 - n / 2) / n) for i in range(n)]
        self._sinc_area = sum(sinc) * 1e-6
        #: The sinc and its sign are the first two of every file.
        signs = tuple(0.5 if v < 0 else 0.0 for v in sinc)
        self._shapes: dict[tuple[float, ...], int] = {tuple(map(abs, sinc)): 1, signs: 2}
        #: The rows of the pulses written before, with the samples that keep each id its own.
        self._sampled: dict[int, tuple[Any, tuple[float, int, int]]] = {}
        self._adc: dict[str, int] = {}
        #: Labels, their chains, and the chain of the next block.
        self._labels: dict[str, int] = {}
        self._chains: dict[tuple[int, int], int] = {}
        self._chain = 0
        #: The ids of the moments played before; most repetitions play the same.
        self._moves: dict[tuple[int, float, float, float], tuple[int, ...]] = {}
        self._lasting: dict[tuple[int, float], int] = {}
        self.grad = g.max_grad_mt_m * 1e-3 * GAMMA_HZ_PER_T
        self.slew = g.max_slew_t_m_s * GAMMA_HZ_PER_T * 1e-6  # Hz/m per us
        #: Four whole turns across the slice, so that an ideal slice is fully spoiled.
        self.spoil = 4e3 / g.slice_mm
        self._readout()

    @cached_property
    def selects(self) -> dict[str, float]:
        """Slice-select gradient of each pulse; a family without one never asks for it."""
        return {u: self._limited("slice-select", self._width(p)) for u, p in self.pulses.items()}

    @cached_property
    def select(self) -> float:
        return self.selects["e"]

    @cached_property
    def rise(self) -> int:
        return self._rise(max(self.selects.values()))

    @cached_property
    def after_pulse(self) -> int:
        """Time from a pulse's centre to the end of its block."""
        return self.rf_us // 2 + self.rise

    def _half(self, use: str) -> float:
        return self.selects[use] * (self.rf_us + self.rise) / 2 * 1e-6

    @cached_property
    def half(self) -> float:
        """Moment from an excitation's centre to the end of its block."""
        return self._half("e")

    @cached_property
    def half_refocus(self) -> float:
        return self._half("r")

    @cached_property
    def crush(self) -> float:
        """With the pulse's own half moment, a whole number of turns: a free induction decay of the
        refocusing pulse is fully crushed at the echo."""
        turn = 1e3 / self.g.slice_mm
        return math.ceil(self.half_refocus / turn + 3) * turn - self.half_refocus

    @property
    def centre(self) -> int:
        """The index in ``rows`` of ky = 0."""
        return self.rows.index(self.g.matrix[0] // 2)

    @cached_property
    def ky_most(self) -> float:
        """The largest phase-encoding moment of the scan."""
        return max(abs(self.ky(row)) for row in self.rows)

    def _width(self, pulse: RFPulse | None) -> float:
        """The gradient (Hz/m) that spreads the band of ``pulse`` over the slice."""
        if pulse is None:
            return TBW / (self.rf_us * 1e-6 * self.g.slice_mm * 1e-3)
        return (pulse.passband_hz + pulse.stopband_hz) / (self.g.slice_mm * 1e-3)

    def _limited(self, what: str, amp: float) -> float:
        if abs(amp) > self.grad * (1 + 1e-9):
            raise ValueError(
                f"the {what} gradient needs {amp / GAMMA_HZ_PER_T * 1e3:.1f} mT/m, over max_grad_mt_m "
                f"{self.g.max_grad_mt_m:g}"
            )
        return amp

    def _rise(self, amp: float) -> int:
        return max(up(abs(amp) / self.slew), RASTER)

    def _readout(self) -> None:
        """The readout with its ADC in the middle of the flat top, so that a line read backwards
        falls on the same samples."""
        nx, dwell = self.g.matrix[1], self.g.dwell_us
        ns = round(dwell * 1e3)
        if abs(ns - dwell * 1e3) > 1e-6 or ns % 100 or ns * nx % 2000:
            raise ValueError(
                f"dwell_us {dwell} must be on the 0.1 us raster, and dwell_us * nx an even number"
            )
        self.read_amp = self._limited("readout", 1e6 / (self.g.fov_mm[1] * 1e-3 * dwell))
        self.read_rise, span = self._rise(self.read_amp), round(nx * dwell)
        self.read_flat = up(span)
        if (self.read_flat - span) % 2:
            raise ValueError(f"dwell_us {dwell} * nx {nx} cannot be centred on the 1 us raster")
        self.read_delay = self.read_rise + (self.read_flat - span) // 2
        self.read_us = 2 * self.read_rise + self.read_flat
        self.read_total = self.read_amp * (self.read_rise + self.read_flat) * 1e-6
        #: The echo is half a dwell after the middle of the readout.
        self.to_echo = self.read_us / 2 + dwell / 2
        self.read_pre = self.read_total / 2 + 0.5e3 / self.g.fov_mm[1]
        self.read_post = self.read_total - self.read_pre

    @staticmethod
    def _id(table: dict[Any, int], row: Any) -> int:
        """The number of ``row``, counted from 1 in the order of first use."""
        return table.setdefault(row, len(table) + 1)

    def _trap(self, row: str) -> int:
        return self._id(self._grads, ("TRAP", row))

    def _add(self, us: int, rf: int = 0, grad: tuple = (0, 0, 0), adc: int = 0) -> None:
        self._blocks.append((us, rf, grad, adc, self._chain))
        self._chain = 0
        self.time += us

    def mark(self, **labels: int) -> None:
        """Sets Pulseq labels (``ECO``, ``SET``, ``REP``, ``SLC`` ...) from the next block on."""
        for name, value in labels.items():
            label = self._id(self._labels, f"{value} {name}")
            self._chain = self._id(self._chains, (label, self._chain))

    def pulse(
        self, flip_deg: float, phase_deg: float, use: str, *, select: bool = True,
        offset_mm: float | None = None,
    ) -> None:  # fmt: skip
        """A slice-selective pulse; ``use`` is a letter of the file format (:func:`slot_of`). Without
        ``select`` it has no gradient and takes the same time. ``offset_mm`` is the place of the slice, by default
        ``slice_offset_mm``."""
        z = (self.g.slice_offset_mm if offset_mm is None else offset_mm) if select else 0.0
        slot = slot_of(use)
        hz, own = self.selects[slot] * z * 1e-3, self.pulses[slot]
        phase = math.radians(phase_deg % 360)
        if hz:  # the phase asked for is that at the centre
            phase = (phase - 2 * math.pi * hz * self.rf_us * 0.5e-6) % (2 * math.pi)
        if own is None:
            row = f"{flip_deg / 360 / self._sinc_area!r} 1 2 0"
        else:
            peak, *ids = self.samples(own.rf_hz, round(own.dt_s * 1e6))
            row = f"{peak * flip_deg / own.flip_deg!r} {ids[0]} {ids[1]} 0"
        rf = self._id(
            self._rf,
            f"{row} {self.rf_us // 2} {self.rise} 0 0 {hz or 0!r} {phase!r} {use}",
        )
        trap = f"{self.selects[slot]!r} {self.rise} {self.rf_us} {self.rise} 0"
        gz = self._trap(trap) if select else 0
        self._add(self.rf_us + 2 * self.rise, rf, (0, 0, gz))

    def samples(self, rf_hz: Any, each_us: int = 1) -> tuple[float, int, int]:
        """``(peak in Hz, shape id, phase id)`` of a pulse of samples ``each_us`` long. An array is read
        once, so do not write to it afterwards."""
        import numpy as np

        if (kept := self._sampled.get(id(rf_hz))) is not None:
            return kept[1]
        size = np.repeat(np.abs(rf_hz), each_us)
        peak = float(size.max())
        if not (math.isfinite(peak) and peak > 0):
            raise ValueError("a pulse needs finite samples that are not all 0")
        turns = np.repeat(np.angle(rf_hz) / (2 * np.pi) % 1.0, each_us)
        shape, phase = (self.shape(v.tolist()) for v in (size / peak, turns))
        self._sampled[id(rf_hz)] = rf_hz, (peak, shape, phase)
        return peak, shape, phase

    def shape(self, values: Iterable[float]) -> int:
        """The id of a shape."""
        return self._id(self._shapes, tuple(values))

    def move(
        self, us: int, what: str, x: float = 0.0, y: float = 0.0, z: float = 0.0, *, of_us: int | None = None
    ) -> None:  # fmt: skip
        """The moments ``x, y, z`` in ``us``, each with the shortest ramps that reach it. ``of_us`` is the option
        ``what`` where a longer one leaves as much more for this move: a refusal then names the least."""
        if (ids := self._moves.get((us, x, y, z))) is None:
            ids = self._moves[us, x, y, z] = self._ramps(us, what, (x, y, z), of_us)
        if us > 0:
            self._add(us, 0, ids)

    def _ramps(self, us: int, what: str, areas: tuple[float, ...], of_us: int | None) -> tuple[int, ...]:
        ids = []
        for axis, area in zip("xyz", areas, strict=True):
            if abs(area) < 1e-9:
                ids.append(0)
                continue
            ramp, amp = self._trapezoid(us, area)
            if abs(amp) > self.grad:
                need = self.lasting(up(max(us, 0)), *areas)
                least = "" if of_us is None else f": {what} of at least {(of_us + need - us) * 1e-3:g}, or a shorter dwell_us"
                raise ValueError(
                    f"{what}: {us} us are too short for a moment of {area:.0f} cycles/m on {axis} within "
                    f"{self.g.max_grad_mt_m:g} mT/m and {self.g.max_slew_t_m_s:g} T/m/s, which takes {need} us{least}"
                )
            ids.append(self._trap(f"{amp!r} {ramp} {us - 2 * ramp} {ramp} 0"))
        return tuple(ids)

    def _trapezoid(self, us: int, area: float) -> tuple[int, float]:
        """Ramp and amplitude of the moment ``area`` in ``us``; infinite when the slew rate forbids it."""
        # The shortest ramp r with r (us - r) >= area / slew.
        root = us * us / 4 - abs(area) * 1e6 / self.slew
        ramp = max(up(us / 2 - math.sqrt(root)), RASTER) if root >= 0 else us
        return ramp, area * 1e6 / (us - ramp) if ramp > 0 and 2 * ramp <= us else math.inf

    def lasting(self, us: int, *areas: float) -> int:
        """``us``, or the shortest time that every moment of ``areas`` needs, as those of thin slices and small pixels do.
        Give the largest moments of the scan, so that all its repetitions last alike."""
        key = us, max(map(abs, areas))
        if (got := self._lasting.get(key)) is None:
            while abs(self._trapezoid(us, key[1])[1]) > self.grad:
                us += RASTER
            got = self._lasting[key] = us
        return got

    def stretch(
        self, us: int, what: str, x: float = 0.0, y: float = 0.0, z: float = 0.0, *, most: Iterable[float] = ()
    ) -> None:  # fmt: skip
        """``move`` that lasts longer than ``us`` where its moments, or the larger ones ``most`` that other
        repetitions play, need it."""
        self.move(self.lasting(us, x, y, z, *most), what, x=x, y=y, z=z)

    def spoiler(
        self, turns: float, us: int = 3000, y: float | None = None, z: float = 0.0, most: float = 0.0
    ) -> None:
        """``turns`` times ``spoil`` on z in ``us``, or in the shortest time a thinner slice or a smaller pixel needs,
        with the moments ``y, z`` of a rewinder of the phase encoding that has up to ``most`` on z."""
        reach = turns * self.spoil + most, 0.0 if y is None else self.ky_most
        self.stretch(us, "the spoiler", y=y or 0.0, z=turns * self.spoil + z, most=reach)

    def wait(self, us: int, what: str) -> None:
        if us < 0:
            raise ValueError(f"{what} is {-us} us too short for this matrix, dwell and slice")
        if us:
            self._add(us)

    def read(
        self, *, sign: int = 1, phase_deg: float = 0.0, sampled: bool = True, angle: float = 0.0
    ) -> None:
        """One line through the centre, ``angle`` radians from x towards y; ``sampled=False`` plays
        the gradient without the ADC."""
        hz = sign * self.read_amp * math.cos(angle) * self.g.read_offset_mm * 1e-3
        adc = self._adc_id(self.g.matrix[1], self.read_delay, phase_deg, hz) if sampled else 0
        grad = self._turned(sign * self.read_amp, angle, self.read_rise, self.read_flat)
        self._add(self.read_us, 0, grad, adc)

    def _turned(self, amp: float, angle: float, rise: int, flat: int) -> tuple[int, int, int]:
        """The ids of one in-plane trapezoid at ``angle``."""
        ids = []
        for c in (math.cos(angle), math.sin(angle)):
            row = f"{amp * c!r} {rise} {flat} {rise} 0"
            ids.append(self._trap(row) if abs(c) > 1e-12 else 0)
        return (ids[0], ids[1], 0)

    def _adc_id(self, samples: int, delay_us: int, phase_deg: float, hz: float = 0.0) -> int:
        phase = math.radians(phase_deg % 360)
        if hz:  # that of the echo, sample nx // 2
            echo = (samples // 2 + 0.5) * self.g.dwell_us * 1e-6
            phase = (phase - 2 * math.pi * hz * echo) % (2 * math.pi)
        row = (
            f"{samples} {round(self.g.dwell_us * 1e3)} {delay_us} 0 0 {hz or 0!r} "
            f"{phase!r} 0"
        )
        return self._id(self._adc, row)

    def _centred(self, sampled: bool) -> None:
        if sampled and self.g.read_offset_mm:
            raise ValueError("read_offset_mm needs whole lines along a constant gradient")

    def ray(
        self, angle: float, samples: int, flat: int, *, phase_deg: float = 0.0, sampled: bool = True
    ) -> None:
        """A readout from the k-space centre outwards, sampled from the start of its ramp."""
        self._centred(sampled)
        adc = self._adc_id(samples, 0, phase_deg) if sampled else 0
        grad = self._turned(self.read_amp, angle, self.read_rise, flat)
        self._add(2 * self.read_rise + flat, 0, grad, adc)

    def arbitrary(
        self, gx: Sequence[float], gy: Sequence[float], samples: int = 0, *, phase_deg: float = 0.0
    ) -> None:
        """In-plane waveforms in Hz/m at the raster edges ``0, 10, 20 ...`` us, linear between them,
        from 0 to 0; ``samples`` > 0 reads from the start."""
        if len(gx) != len(gy) or len(gx) < 2 or any((gx[0], gx[-1], gy[0], gy[-1])):
            raise ValueError("gx and gy must have one length from 2 and begin and end at 0")
        ends = range(1, len(gx))
        step = max(math.hypot(gx[i] - gx[i - 1], gy[i] - gy[i - 1]) for i in ends)
        top = max(map(math.hypot, gx, gy))
        if top > self.grad * (1 + 1e-9) or step > self.slew * RASTER * (1 + 1e-9):
            raise ValueError("the waveform exceeds max_grad_mt_m or max_slew_t_m_s")
        times = self.shape(range(len(gx)))
        ids = []
        for wave in (gx, gy):
            amp = max(abs(float(v)) for v in wave)
            if amp == 0.0:
                ids.append(0)
                continue
            shape = self.shape(float(v) / amp for v in wave)
            row = f"{amp!r} 0.0 0.0 {shape} {times} 0"
            ids.append(self._id(self._grads, ("GRADIENTS", row)))
        us = (len(gx) - 1) * RASTER
        if samples * self.g.dwell_us > us + 1e-9:
            raise ValueError(f"{samples} samples do not fit a waveform of {us} us")
        self._centred(samples > 0)
        adc = self._adc_id(samples, 0, phase_deg) if samples else 0
        self._add(us, 0, (ids[0], ids[1], 0), adc)

    def ky(self, row: int) -> float:
        return (row - self.g.matrix[0] // 2) * 1e3 / self.g.fov_mm[0]

    def kz(self, k: int, partitions: int) -> float:
        return (k - partitions // 2) * 1e3 / self.g.slice_mm

    def text(self, name: str) -> str:
        fy, fx = (v * 1e-3 for v in self.g.fov_mm)
        out = ["# Pulseq sequence file", "# Written by spectramr_io", "", "[VERSION]", "major 1",
               "minor 5", "revision 0", "", "[DEFINITIONS]", "AdcRasterTime 1e-07",
               "BlockDurationRaster 1e-05", f"FOV {fx!r} {fy!r} {self.g.slice_mm * 1e-3!r}",
               "GradientRasterTime 1e-05", f"Name {name}", "RadiofrequencyRasterTime 1e-06",
               f"TotalDuration {self.time * 1e-6!r}", "", "[BLOCKS]"]  # fmt: skip
        out += [
            f"{i} {us // RASTER} {rf} {x} {y} {z} {adc} {ext}"
            for i, (us, rf, (x, y, z), adc, ext) in enumerate(self._blocks, 1)
        ]
        out += ["", "[RF]", *(f"{i} {row}" for i, row in enumerate(self._rf, 1))]
        for title in ("GRADIENTS", "TRAP"):
            rows = [f"{i} {row}" for i, (kind, row) in enumerate(self._grads, 1) if kind == title]
            if rows or title == "TRAP":
                out += ["", f"[{title}]", *rows]
        out += ["", "[ADC]", *(f"{i} {row}" for i, row in enumerate(self._adc, 1))]
        if self._chains:
            out += ["", "[EXTENSIONS]", *(f"{i} 1 {a} {b}" for (a, b), i in self._chains.items())]
            out += ["extension LABELSET 1", *(f"{i} {row}" for row, i in self._labels.items())]
        out += ["", "[SHAPES]", ""]
        for i, shape in enumerate(self._shapes, 1):
            out += [f"shape_id {i}", f"num_samples {len(shape)}", *map(repr, shape), ""]
        body = "\n".join(out) + "\n"
        digest = hashlib.md5(body.encode(), usedforsecurity=False).hexdigest()
        return f"{body}\n[SIGNATURE]\nType md5\nHash {digest}\n"


def until(w: Writer, start: int, us: int, what: str) -> None:
    """Waits until ``us`` after ``start``."""
    w.wait(start + us - w.time, what)
