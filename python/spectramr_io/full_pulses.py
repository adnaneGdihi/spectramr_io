"""RF pulses played in full: ``play(..., pulses=FullPulses())``. SIMULATED.

By default a play turns every cell by the nominal flip angle times its B1. With :class:`FullPulses` each
cell gets the rotation that the samples of the pulse make at its own frequency (chemical shift, B0 and
the gradients under the pulse), position and B1 (``pulse_rotation``). Frequency offsets of pulses and
readouts, multiband and adiabatic pulses are then played, a slice bends with the off-resonance, and the
pulse of one slice also acts on its neighbours. :class:`TransmitArray` sends through several channels.

Not in it: relaxation, diffusion and concomitant fields during a pulse, which act as if the pulse were
at its centre. ``relaxation_bound`` refuses a pulse too long for that.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import exact_products
from spectramr_io.pulse_rotation import Rotation, distinct_pulses, relaxation_error, unmerged

__all__ = ["FullPulses", "TransmitArray"]

#: Shares of the largest flip angle of a pulse whose coherences are followed: the edge of a slice sees them all.
_SHARES = (0.25, 0.5, 0.75, 1.0)
#: Tissues that stand for all in the check of the relaxation.
_TISSUES = 64


@dataclass(frozen=True)
class TransmitArray:
    """``maps`` complex64 ``(channel, h, w)``, or ``(channel, L, h, w)`` for the layers of a volume: the
    B1+ of each channel over the nominal B1. ``weights`` is the static shim, one complex number per
    channel. ``waves`` gives channels their own waveforms: one entry per different pulse of the sequence, in the
    order of first play, that is None (the shim plays the pulse of the file) or complex
    ``(step, channel)`` in Hz, a row for every RF sample of the file. ``b1_scale`` of the scanner multiplies all."""

    maps: Any
    weights: tuple[complex, ...]
    waves: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        import torch

        m = self.maps
        if not isinstance(m, torch.Tensor) or m.dtype != torch.complex64 or m.ndim not in (3, 4):
            raise ValueError("TransmitArray: maps must be complex64 (channel, [layer,] y, x)")
        weights = tuple(complex(w) for w in self.weights)
        if len(weights) != len(m) or not all(math.isfinite(abs(w)) for w in weights):
            raise ValueError(
                f"TransmitArray: weights needs one finite number per channel, {len(m)}"
            )
        object.__setattr__(self, "weights", weights)


@dataclass(frozen=True)
class FullPulses:
    """``tolerance`` bounds the error of a cell's spinor by interpolation (1 is a whole turn), as measured between
    the nodes. ``relaxation_bound`` is the largest error, averaged over the
    tissues by their density, that one rotation instead of relaxation during the pulse may make in the
    magnetisation, over that of equilibrium. A 2-D play integrates ``slice_bins`` bins over
    ``slice_extent`` slice thicknesses. ``transmit`` is a :class:`TransmitArray`, or None for one channel.

    Cost: the default 45 bins of a fast spin echo of 8 echoes (128 x 128, 4 coils) take 12.7 s on a V100, against
    0.6 s for the hard pulses with ``slice_profile="bloch"`` and 15 bins; the time grows with ``slice_bins``."""

    tolerance: float = 1e-3
    relaxation_bound: float = 0.05
    slice_bins: int = 45
    slice_extent: float = 3.0
    transmit: TransmitArray | None = None

    def __post_init__(self) -> None:
        if not 1e-6 <= self.tolerance <= 0.1:
            raise ValueError(f"FullPulses: tolerance must be in [1e-6, 0.1], got {self.tolerance}")
        if not 0 < self.relaxation_bound <= 2:
            raise ValueError(
                f"FullPulses: relaxation_bound must be in (0, 2], got {self.relaxation_bound}"
            )
        bins = self.slice_bins
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise ValueError(f"FullPulses: slice_bins must be a positive int, got {bins!r}")
        if not 1.0 <= self.slice_extent <= 100.0:
            raise ValueError(
                f"FullPulses: slice_extent must be in [1, 100], got {self.slice_extent}"
            )
        if self.transmit is not None and not isinstance(self.transmit, TransmitArray):
            raise TypeError(f"FullPulses: transmit must be a TransmitArray, got {self.transmit!r}")

    @property
    def record(self) -> dict[str, Any]:
        """The plain values of the option."""
        t = self.transmit
        return {
            "tolerance": self.tolerance,
            "relaxation_bound": self.relaxation_bound,
            "slice_bins": self.slice_bins,
            "slice_extent": self.slice_extent,
            "transmit_weights": None if t is None else t.weights,
            "transmit_waves": 0 if t is None else sum(w is not None for w in t.waves),
        }


def refuse_beside(scanner: Any, method: str = "cells", flow: Any = None) -> None:
    """Refuses, by name, what a play with full pulses does not serve."""
    if method != "cells":
        raise ValueError(f"play: full pulses are served by method 'cells' alone, got {method!r}")
    if flow is not None:
        raise ValueError("play: full pulses do not serve moving blood; leave the flow out")
    errors = scanner.errors
    if errors is None:
        return
    names = set(errors.beyond_scan()) - {"motion"}
    if "slice_profile" in names:
        raise ValueError(
            "play: full pulses make the slice profile themselves; leave slice_profile uniform"
        )
    if names:
        raise ValueError(f"play: full pulses do not serve {', '.join(sorted(names))}")


def selective(seq: Any) -> bool:
    """Whether a z gradient lies under some pulse of ``seq``."""
    return any(p["gz"] != 0.0 for p in _native.sequence_pulses(seq.native))


class PulseStack:
    """The rotations of the pulses of ``seq`` in the layers of one play. ``f_hz`` of a layer is the
    off-resonance ``(pose, cell)``."""

    def __init__(
        self,
        full: FullPulses,
        seq: Any,
        layers: Sequence[Any],
        field_t: float,
        pose_of: list[int],
        z_mm: Sequence[float],
    ) -> None:
        self.full, self.field_t, self.z_mm = full, field_t, z_mm
        self.pulses, of_event = distinct_pulses(seq, field_t)
        waves = () if full.transmit is None else full.transmit.waves
        if waves and len(waves) != len(self.pulses):
            raise ValueError(f"TransmitArray: waves needs one entry per pulse, {len(self.pulses)}")
        self.waves = [None] * len(self.pulses)
        for i, wave in enumerate(waves):
            if wave is not None:
                self.waves[i] = self._wave(seq, i, of_event.index(i), wave)
        poses, excited = [], 0
        for excites, _ in _native.sequence_pulse_roles(seq.native):
            excited += excites
            poses.append(pose_of[max(0, excited - 1)] if pose_of else 0)
        #: The pairs of pulse and pose that are played, and that of every pulse.
        self.kinds = sorted(set(zip(of_event, poses, strict=True)))
        self.spin_of = [self.kinds.index(v) for v in zip(of_event, poses, strict=True)]
        self._check_relaxation(layers)
        self.rotations = [
            Rotation(p, tolerance=full.tolerance, waves=w, layers=len(z_mm))
            for p, w in zip(self.pulses, self.waves, strict=True)
        ]

    def _wave(self, seq: Any, i: int, event: int, wave: Any) -> Any:
        """The channels' waveform on the merged steps of pulse ``i``, which then stay unmerged."""
        import numpy as np

        pulse = unmerged(_native.sequence_pulses(seq.native, self.field_t)[event])
        wave = np.asarray(wave, dtype=np.complex128)
        transmit = self.full.transmit
        channels = 0 if transmit is None else len(transmit.weights)
        if wave.shape != (len(pulse.b_hz), channels) or not np.isfinite(wave).all():
            raise ValueError(
                f"TransmitArray: the waves of pulse {i} must be finite and "
                f"{(len(pulse.b_hz), channels)}, got {wave.shape}"
            )
        self.pulses[i] = pulse
        return wave

    def _check_relaxation(self, layers: Sequence[Any]) -> None:
        import torch

        rows = [torch.stack((m.t1_ms, m.t2_ms, m.pd)).flatten(1) for m in layers]
        cells = torch.cat(rows, 1)
        cells = cells[:, cells[2] > 0]
        if not cells.shape[1]:
            return
        pick = torch.linspace(0, cells.shape[1] - 1, _TISSUES, device=cells.device).long()
        t1, t2, pd = cells[:, torch.argsort(cells[1])[pick]].double().cpu().numpy()
        for i, (pulse, wave) in enumerate(zip(self.pulses, self.waves, strict=True)):
            if wave is not None:
                pulse = replace(pulse, b_hz=wave.sum(1))
            error = relaxation_error(pulse, t1 * 1e-3, t2 * 1e-3) @ pd / pd.sum()
            if error > self.full.relaxation_bound:
                raise ValueError(
                    f"play: pulse {i} of {pulse.duration_s * 1e3:.2f} ms is too long for these tissues: one rotation "
                    f"puts the magnetisation {error:.3f} off, over relaxation_bound {self.full.relaxation_bound}"
                )

    def flips(self) -> list[list[float]]:
        """Rows of flip angles, one per pulse, whose coherences the engine keeps."""
        import numpy as np

        most = []
        for pulse, wave in zip(self.pulses, self.waves, strict=True):
            size = np.abs(pulse.b_hz) if wave is None else np.abs(wave).sum(1)
            # No rotation is larger than the sum of the steps' angles.
            most.append(min(180.0, 360.0 * float(size @ pulse.dt_s)))
        return [[share * most[self.kinds[k][0]] for k in self.spin_of] for share in _SHARES]

    def _transmit(self, b1: Any, layer: int) -> tuple[Any, Any]:
        """The transmit scale ``(cell,)`` of the shim and that ``(channel, cell)`` of every channel."""
        import torch

        t = self.full.transmit
        if t is None:
            return b1, None
        maps = t.maps if t.maps.ndim == 3 else t.maps[:, layer]
        maps = maps.flatten(1)
        if maps.shape[1] != b1.numel() or maps.device != b1.device:
            raise ValueError("TransmitArray: maps must lie on the grid and device of the object")
        each = maps * b1
        weights = torch.tensor(t.weights, dtype=torch.complex64, device=b1.device)
        with exact_products(each):
            return weights @ each, each

    def of_layer(self, layer: int, ppm: Any, b0: Any, b1: Any, where: Any) -> Any:
        """``(2 * kind, h, w)`` complex64: ``ppm`` ``(h, w)``, ``b0`` and ``b1`` ``(pose, h, w)`` and
        ``where`` ``(pose, 3, h, w)`` mm."""
        import torch

        from spectramr_io.nuclei import GAMMA_MHZ_T

        if self.full.transmit is not None and len(b1) > 1:
            raise ValueError("play: a TransmitArray under a moving object is not served")
        to_come = 1e-3 * (self.z_mm[-1] - self.z_mm[layer])
        out = []
        for i, pose in self.kinds:
            scale, each = self._transmit(b1[pose].flatten(), layer)
            f = b0[pose].double().flatten() + ppm.double().flatten() * GAMMA_MHZ_T * self.field_t
            b = scale if self.waves[i] is None else each
            spins = self.rotations[i].of(f, b, where[pose].flatten(1) * 1e-3, to_come)
            out.append(spins.unflatten(1, tuple(ppm.shape)))
        return torch.cat(out).contiguous()


def demodulated(seq: Any, signal: Any, t_s: Any, samples: Sequence[int], field_t: float) -> Any:
    """``signal`` ``(coil, sample)`` as an ADC with the frequency offsets of ``seq`` reads it; its phase counts
    from the start of every event."""
    import numpy as np
    import torch

    offsets = _native.sequence_adc_offsets(seq.native, field_t)
    if not any(offsets):
        return signal
    turns, at = np.zeros(len(t_s)), 0
    for f, n in zip(offsets, samples, strict=True):
        t = np.asarray(t_s[at : at + n])
        if n < 2 and f:
            raise ValueError("play: an ADC of one sample with a frequency offset is not served")
        turns[at : at + n] = f * (t - t[0] + 0.5 * (t[-1] - t[0]) / max(1, n - 1))
        at += n
    turns -= np.rint(turns)
    phase = torch.from_numpy(np.exp(2j * np.pi * turns)).to(signal.device, signal.dtype)
    return signal * phase
