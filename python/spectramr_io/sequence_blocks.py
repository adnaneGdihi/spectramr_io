"""The blocks of a Pulseq file: slice-selective pulses, gradients and readouts on the
10 us raster within the gradient limits, rendered as signed 1.5.0 text.

Areas are gradient moments in cycles/m, times in us. ``x`` is the readout, ``y`` the phase-encode and
``z`` the slice axis; sample ``nx // 2`` of a readout is its echo, row ``ny // 2`` is ky = 0.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.rf_design import RFPulse
from spectramr_io.sequence_sampling import sampled_rows

__all__ = ["Geometry", "Writer", "dummy_count", "flip_angle", "until"]

RASTER = 10
#: Ids of the shapes after the two of the sinc pulse.
_FIRST_SHAPE = 2
#: Time-bandwidth product of the Hamming-windowed sinc pulses, as in ``write_spin_echo``.
TBW = 4.0


def raster(name: str, ms: float) -> int:
    """``ms`` in whole us on the 10 us raster, or an error naming it."""
    us = round(ms * 1e3)
    if not ms > 0 or abs(us - ms * 1e3) > 1e-6 or us % RASTER:
        raise ValueError(f"{name} must be a positive multiple of 0.01 ms, got {ms}")
    return us


def up(us: float) -> int:
    return math.ceil(us / RASTER - 1e-9) * RASTER


@dataclass(frozen=True)
class Geometry:
    """The image and the gradient system. ``matrix`` and ``fov_mm`` are ``(y, x)``.

    ``slice_offset_mm`` moves the slice and ``read_offset_mm`` the field of view along x, by frequency offsets.
    ``excitation``, ``refocusing`` and ``inversion`` are pulses of ``rf_design`` in place of the sinc, each as long as
    ``pulse_ms``, whose passband is the slice; all but a symmetric small-tip or sinc-like pulse, and every offset, need
    ``play(pulses=FullPulses())``.

    ``partial_fourier``, ``acceleration`` and ``acs_lines`` choose the phase encodes that are played
    (``sequence_sampling.sampled_rows``), of the families that offer them."""

    matrix: tuple[int, int]
    fov_mm: tuple[float, float]
    slice_mm: float
    dwell_us: float = 20.0
    pulse_ms: float = 2.0
    max_grad_mt_m: float = 40.0
    max_slew_t_m_s: float = 150.0
    slice_offset_mm: float = 0.0
    read_offset_mm: float = 0.0
    excitation: RFPulse | None = None
    refocusing: RFPulse | None = None
    inversion: RFPulse | None = None
    partial_fourier: float = 1.0
    acceleration: int = 1
    acs_lines: int = 0

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.slice_offset_mm, self.read_offset_mm)):
            raise ValueError("slice_offset_mm and read_offset_mm must be finite")
        for name in ("excitation", "refocusing", "inversion"):
            self._fits(name, getattr(self, name))
        if len(self.matrix) != 2 or any(int(n) != n or n < 2 or n % 2 for n in self.matrix):
            raise ValueError(f"matrix must be two even numbers, got {self.matrix}")
        lengths = (*self.fov_mm, self.slice_mm, self.dwell_us, self.max_grad_mt_m)
        if len(self.fov_mm) != 2 or not all(v > 0 for v in (*lengths, self.max_slew_t_m_s)):
            raise ValueError(f"every length, dwell and gradient limit must be positive: {self}")
        if raster("pulse_ms", self.pulse_ms) % (2 * RASTER):
            raise ValueError(f"pulse_ms must be a multiple of 0.02 ms, got {self.pulse_ms}")
        self.rows()

    def rows(self) -> list[int]:
        """The rows of the matrix that are played, in rising order."""
        return sampled_rows(
            self.matrix[0], self.partial_fourier, self.acceleration, self.acs_lines
        )

    def _fits(self, name: str, pulse: Any) -> None:
        if pulse is None:
            return
        if not isinstance(pulse, RFPulse):
            raise TypeError(f"{name} must be an RFPulse of rf_design, got {type(pulse).__name__}")
        if not math.isclose(pulse.duration_s * 1e3, self.pulse_ms, rel_tol=1e-9):
            raise ValueError(
                f"{name} lasts {pulse.duration_s * 1e3:g} ms and pulse_ms is {self.pulse_ms:g}"
            )
        step = pulse.dt_s * 1e6
        if abs(step - round(step)) > 1e-6 or round(step) < 1:
            raise ValueError(f"{name}: samples of {step:g} us are not on the 1 us raster")


class Writer:
    """Collects blocks; :meth:`text` renders them."""

    def __init__(self, g: Geometry) -> None:
        self.g = g
        self.time = 0
        self.rows = g.rows()
        #: The designed pulse of each use, or None for the sinc.
        self.pulses = {"e": g.excitation, "r": g.refocusing, "i": g.inversion}
        #: Gradients played between an excitation of ``gradient_echo`` and its prephaser.
        self.after_excitation: Callable[[], None] = lambda: None
        self._blocks: list[tuple[int, int, tuple[int, int, int], int, int]] = []
        self._rf: dict[str, int] = {}
        #: Trapezoids and sampled gradients share their ids.
        self._grads: dict[tuple[str, str], int] = {}
        self._shapes: dict[tuple[float, ...], int] = {}
        self._adc: dict[str, int] = {}
        #: Labels, their chains, and the chain of the next block.
        self._labels: dict[str, int] = {}
        self._chains: dict[tuple[int, int], int] = {}
        self._chain = 0
        self._designs: dict[tuple[int, float], str] = {}
        #: The ids of the moments played before; most repetitions play the same.
        self._moves: dict[tuple[int, float, float, float], tuple[int, ...]] = {}
        self.grad = g.max_grad_mt_m * 1e-3 * GAMMA_HZ_PER_T
        self.slew = g.max_slew_t_m_s * GAMMA_HZ_PER_T * 1e-6  # Hz/m per us
        self.rf_us = raster("pulse_ms", g.pulse_ms)
        #: Slice-select gradient of each use of a pulse.
        self.selects = {
            u: self._limited("slice-select", self._width(p)) for u, p in self.pulses.items()
        }
        self.select = self.selects["e"]
        self.rise = self._rise(max(self.selects.values()))
        #: Moment and time from a pulse's centre to the end of its block.
        self.half = self.select * (self.rf_us + self.rise) / 2 * 1e-6
        self.after_pulse = self.rf_us // 2 + self.rise
        #: Four whole turns across the slice, so that an ideal slice is fully spoiled.
        turn = 1e3 / g.slice_mm
        self.spoil = 4 * turn
        #: With the pulse's own half moment, a whole number of turns: a free induction decay of the
        #: refocusing pulse is fully crushed at the echo.
        self.half_refocus = self.selects["r"] * (self.rf_us + self.rise) / 2 * 1e-6
        self.crush = math.ceil(self.half_refocus / turn + 3) * turn - self.half_refocus
        self._readout()
        x = [(i + 0.5 - self.rf_us / 2) / self.rf_us for i in range(self.rf_us)]
        self._sinc = [
            math.sin(math.pi * TBW * v) / (math.pi * TBW * v)
            * (0.54 + 0.46 * math.cos(2 * math.pi * v))
            for v in x
        ]  # fmt: skip
        self._sinc_area = sum(self._sinc) * 1e-6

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
        """A slice-selective pulse; ``use`` is a letter of the file format, and any but ``r`` and ``i`` plays the
        excitation pulse. Without
        ``select`` it has no gradient and takes the same time. ``offset_mm`` is the place of the slice, by default
        ``slice_offset_mm``."""
        z = (self.g.slice_offset_mm if offset_mm is None else offset_mm) if select else 0.0
        slot = use if use in self.selects else "e"
        hz, own = self.selects[slot] * z * 1e-3, self.pulses[slot]
        phase = math.radians(phase_deg % 360)
        if hz:  # the phase asked for is that at the centre
            phase = (phase - 2 * math.pi * hz * self.rf_us * 0.5e-6) % (2 * math.pi)
        if own is None:
            row = f"{flip_deg / 360 / self._sinc_area!r} 1 2 0"
        else:
            row = self._designed(own, flip_deg)
        rf = self._id(
            self._rf,
            f"{row} {self.rf_us // 2} {self.rise} 0 0 {hz or 0!r} {phase!r} {use}",
        )
        trap = f"{self.selects[slot]!r} {self.rise} {self.rf_us} {self.rise} 0"
        gz = self._trap(trap) if select else 0
        self._add(self.rf_us + 2 * self.rise, rf, (0, 0, gz))

    def _designed(self, pulse: RFPulse, flip_deg: float) -> str:
        """``amplitude, shape, phase and time ids`` of ``pulse`` scaled to ``flip_deg``."""
        import numpy as np

        # The pulses live as long as the writer, so their ids stay theirs.
        if (row := self._designs.get((id(pulse), flip_deg))) is not None:
            return row
        size = np.repeat(np.abs(pulse.rf_hz), round(pulse.dt_s * 1e6))
        turns = np.repeat(np.angle(pulse.rf_hz) / (2 * np.pi) % 1.0, round(pulse.dt_s * 1e6))
        peak = float(size.max())
        shapes = (tuple((size / peak).tolist()), tuple(turns.tolist()))
        ids = [self._id(self._shapes, s) + _FIRST_SHAPE for s in shapes]
        row = f"{peak * flip_deg / pulse.flip_deg!r} {ids[0]} {ids[1]} 0"
        self._designs[id(pulse), flip_deg] = row
        return row

    def move(self, us: int, what: str, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        """The moments ``x, y, z`` in ``us``, each with the shortest ramps that reach it."""
        if (ids := self._moves.get((us, x, y, z))) is None:
            ids = self._moves[us, x, y, z] = self._ramps(us, what, x, y, z)
        if us > 0:
            self._add(us, 0, ids)

    def _ramps(self, us: int, what: str, x: float, y: float, z: float) -> tuple[int, ...]:
        ids = []
        for axis, area in zip("xyz", (x, y, z), strict=True):
            if abs(area) < 1e-9:
                ids.append(0)
                continue
            ramp, amp = self._trapezoid(us, area)
            if abs(amp) > self.grad:
                raise ValueError(
                    f"{what}: {us} us are too short for a moment of {area:.0f} cycles/m on {axis} "
                    f"within {self.g.max_grad_mt_m:g} mT/m and {self.g.max_slew_t_m_s:g} T/m/s"
                )
            ids.append(self._trap(f"{amp!r} {ramp} {us - 2 * ramp} {ramp} 0"))
        return tuple(ids)

    def _trapezoid(self, us: int, area: float) -> tuple[int, float]:
        """Ramp and amplitude of the moment ``area`` in ``us``; infinite when the slew rate forbids it."""
        # The shortest ramp r with r (us - r) >= area / slew.
        root = us * us / 4 - abs(area) * 1e6 / self.slew
        ramp = max(up(us / 2 - math.sqrt(root)), RASTER) if root >= 0 else us
        return ramp, area * 1e6 / (us - ramp) if ramp > 0 and 2 * ramp <= us else math.inf

    def spoiler(
        self, turns: float, us: int = 3000, y: float = 0.0, z: float = 0.0, most: float = 0.0
    ) -> None:
        """``turns`` times ``spoil`` on z in ``us``, or in the shortest time a thinner slice needs,
        with the moments ``y, z`` of a rewinder that has up to ``most`` on z."""
        while abs(self._trapezoid(us, turns * self.spoil + most)[1]) > self.grad:
            us += RASTER
        self.move(us, "the spoiler", y=y, z=turns * self.spoil + z)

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
        times = self._id(self._shapes, tuple(range(len(gx)))) + _FIRST_SHAPE
        ids = []
        for wave in (gx, gy):
            amp = max(abs(float(v)) for v in wave)
            if amp == 0.0:
                ids.append(0)
                continue
            shape = self._id(self._shapes, tuple(float(v) / amp for v in wave)) + _FIRST_SHAPE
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
        shapes = ([abs(v) for v in self._sinc], [0.5 if v < 0 else 0.0 for v in self._sinc])
        for i, shape in enumerate((*shapes, *self._shapes), 1):
            out += [f"shape_id {i}", f"num_samples {len(shape)}", *map(repr, shape), ""]
        body = "\n".join(out) + "\n"
        digest = hashlib.md5(body.encode(), usedforsecurity=False).hexdigest()
        return f"{body}\n[SIGNATURE]\nType md5\nHash {digest}\n"


def dummy_count(given: int | None, tr_ms: float) -> int:
    """``given`` dummy repetitions, or as many as last 3 s."""
    if given is None:
        return math.ceil(3000.0 / tr_ms)
    if isinstance(given, bool) or not isinstance(given, int) or given < 0:
        raise ValueError(f"dummies must be a whole number from 0, got {given!r}")
    return given


def flip_angle(name: str, deg: float, most: float = 180.0) -> float:
    if not 0 < deg <= most:
        raise ValueError(f"{name} must be in (0, {most:g}] degrees, got {deg}")
    return float(deg)


def until(w: Writer, start: int, us: int, what: str) -> None:
    """Waits until ``us`` after ``start``."""
    w.wait(start + us - w.time, what)
