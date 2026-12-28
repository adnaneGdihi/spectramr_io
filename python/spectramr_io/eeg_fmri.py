r"""EEG recorded during a functional series: one brain activity seen twice, and what the scanner and the heart add to it. SIMULATED.

:func:`record_eeg` takes the protocol and the activation of a ``functional_series`` and returns the potential of every electrode: an alpha rhythm that falls while the task is on, as
the BOLD signal of visual cortex rises (they correlate negatively, doi:10.1162/imag.a.1442), plus

* the gradient artefact, :math:`\sum_a s_a\, dG_a / dt` of the sequence that is played, once per slice, with ``s`` the loop that the wires of an electrode make. A loop of 50 cm\ :sup:`2` in 20 T/s gives
  100 mV (doi:10.1016/j.neuroimage.2010.09.079);
* the pulse artefact, a wave after each heartbeat of more than 50 uV in most people (doi:10.1006/nimg.1998.0361);
* the noise of the recorder.

:func:`remove_gradient` and :func:`remove_pulse` subtract the mean of the epochs around each one (doi:10.1006/nimg.2000.0599, doi:10.1006/nimg.1998.0361); :func:`alpha_course` gives the
amplitude of the rhythm that is left and :func:`expected_bold` the response it predicts.

ASSUMPTIONS: every amplitude but those named, the shape of the pulse artefact, its delay of 0.21 s, and that alpha falls with the task at once. Not modelled: sources in the head and a conductor
model (electrodes differ by a weight), radio-frequency pulses, motion of the head in the field, vibration, the filter of the recorder.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.functional_paradigm import DT, HRF, Rest, hrf_kernel, task_response
from spectramr_io.heart_rhythm import Heartbeat, true_waves

__all__ = [
    "Eeg", "EegSetup", "alpha_course", "expected_bold", "record_eeg", "remove_gradient", "remove_pulse",
]  # fmt: skip

#: Seconds from the R wave to the start of the pulse artefact, and how long it lasts.
PULSE_DELAY_S, PULSE_S = 0.21, 0.5


@dataclass(frozen=True)
class EegSetup:
    """``rate_hz`` samples a second of ``channels`` electrodes. ``alpha_uv`` is the amplitude of the rhythm at rest at ``alpha_hz``; over a second they wander by ``alpha_spread`` of the amplitude and by ``alpha_width_hz``; full activity
    takes away the share ``suppression``. ``loop_cm2`` is the area between the wires of an electrode, ``offset_mm`` how far from the centre of the gradients it lies, ``pulse_uv`` the size of the pulse
    artefact, which changes by ``pulse_spread`` from beat to beat, and ``clock_ppm`` how much faster the clock of the recorder runs than that of the scanner."""

    channels: int = 8
    rate_hz: float = 5000.0
    alpha_hz: float = 10.0
    alpha_uv: float = 20.0
    alpha_spread: float = 0.1
    alpha_width_hz: float = 0.5
    suppression: float = 0.6
    loop_cm2: float = 50.0
    offset_mm: float = 100.0
    pulse_uv: float = 80.0
    pulse_spread: float = 0.1
    noise_uv: float = 2.0
    clock_ppm: float = 0.0

    def __post_init__(self) -> None:
        if self.channels < 1 or not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError(f"eeg_fmri: needs a channel and finite values: {self}")
        if not (self.rate_hz > 100 and 1 <= self.alpha_hz <= 40):
            raise ValueError("eeg_fmri: needs rate_hz above 100 and alpha_hz in [1, 40]")
        if not (0 <= self.suppression <= 1 and 0 <= self.alpha_spread < 0.5 and 0 <= self.pulse_spread < 0.5):  # fmt: skip
            raise ValueError("eeg_fmri: suppression is in [0, 1] and the spreads in [0, 0.5)")
        if (
            min(
                self.alpha_uv,
                self.loop_cm2,
                self.offset_mm,
                self.pulse_uv,
                self.noise_uv,
                self.alpha_width_hz,
            )
            < 0
        ):
            raise ValueError("eeg_fmri: amplitudes and sizes must be at least 0")


@dataclass(frozen=True)
class Eeg:
    """``signal_uv`` float32 ``(channel, sample)`` is what the recorder stores: the sum of ``brain_uv``, ``gradient_uv``, ``pulse_uv`` and noise, the truth of each. ``alpha_uv`` ``(sample,)`` is the
    true amplitude of the rhythm and ``weights`` ``(channel,)`` its share in each electrode. ``slice_onsets_s`` and ``r_waves_s`` are the marks that the scanner and the ECG give."""

    signal_uv: Any
    brain_uv: Any
    gradient_uv: Any
    pulse_uv: Any
    alpha_uv: Any
    weights: Any
    rate_hz: float
    slice_onsets_s: tuple[float, ...]
    r_waves_s: tuple[float, ...]
    record: dict
    simulated: bool = True


def _gradient(protocol: Any, slices: int, slice_mm: float, t: Any, setup: EegSetup, loops: Any) -> Any:  # fmt: skip
    """Microvolt ``(channel, sample)``: the mean over each sample of the slope of the gradients, times the loops."""
    import torch

    from spectramr_io.dispatch import exact_products

    seq = protocol.sequence(slice_mm)
    period = protocol.volume_s(slices) / slices
    start = seq.timeline()[0].t_excitation_s
    step = 1e-5
    wave = seq.gradients(step, start_s=start, duration_s=min(period, seq.duration_s - start))
    wave = torch.as_tensor(np.ascontiguousarray(wave), device=t.device).double()
    if len(wave) < round(period / step):
        wave = torch.cat([wave, wave.new_zeros((round(period / step) + 1 - len(wave), 3))])

    def at(times: Any) -> Any:
        place = torch.remainder(times, period) / step
        low = place.floor().long().clamp(max=len(wave) - 2)
        return torch.lerp(wave[low], wave[low + 1], (place - low)[:, None].clamp(0, 1))

    dt = 1 / setup.rate_hz
    end = protocol.volumes * protocol.volume_s(slices)
    slope = (at(t + dt) - at(t)) / dt * (t < end)[:, None]
    with exact_products(slope):
        return (loops @ slope.T * 1e6).float()


def record_eeg(
    protocol: Any, spec: Any, *, slices: int, slice_mm: float, heartbeat: Heartbeat, seed: int, setup: EegSetup | None = None,
    condition: int = 0, device: Any = "cpu",
) -> Eeg:  # fmt: skip
    """The recording of the whole series of ``protocol`` (``FunctionalProtocol``, echo planar) with the task of ``spec`` (``FunctionalSpec``), whose ``condition`` drives the rhythm. ``slices``
    and ``slice_mm`` are those of the series. The same ``seed`` gives the same bits on one device."""
    import torch

    setup = EegSetup() if setup is None else setup
    if isinstance(spec.paradigm, Rest):
        raise ValueError("eeg_fmri: needs a task, blocks or events; a Rest has no activity here")
    if not 0 <= condition < len(spec.paradigm):
        raise ValueError(f"eeg_fmri: no condition {condition}; the task has {len(spec.paradigm)}")
    if protocol.tr_s is None:
        raise ValueError("eeg_fmri: a gradient_echo series has no slice that repeats; use echo_planar")  # fmt: skip
    if heartbeat.gate_ms is not None or heartbeat.triggers_s is not None:
        raise ValueError(
            "eeg_fmri: the slices follow the clock, not the heart; give a Heartbeat without gate_ms and triggers_s"
        )
    total = protocol.volumes * protocol.volume_s(slices)
    n = int(total * setup.rate_hz)
    t = torch.arange(n, device=device, dtype=torch.float64) / (setup.rate_hz * (1 + setup.clock_ppm * 1e-6))  # fmt: skip
    draw = lambda key: torch.Generator(device=device).manual_seed(  # noqa: E731
        _native.derive_seed(int(seed), "eeg_fmri", [key])
    )
    few = lambda key, *shape: torch.randn(shape, generator=torch.Generator().manual_seed(  # noqa: E731
        _native.derive_seed(int(seed), "eeg_fmri", [key])), dtype=torch.float64).to(device)  # fmt: skip
    coarse = np.arange(0.0, total + 2 * DT, DT)
    activity = torch.as_tensor(task_response(spec.paradigm[condition], np.ones(1), coarse), device=device)  # fmt: skip

    def between(course: Any, times: Any) -> Any:
        place = (times / DT).clamp(0, len(course) - 1.001)
        low = place.floor().long()
        return torch.lerp(course[low], course[low + 1], place - low)

    # A pure tone on a harmonic of the slices would go with their artefact, so the frequency wanders.
    def slow(key: int) -> Any:
        wide = torch.nn.functional.avg_pool1d(few(key, 1, 1, len(coarse)), 21, 1, 10, count_include_pad=False)  # fmt: skip
        return wide[0, 0] * math.sqrt(21)

    size = 1 + setup.alpha_spread * slow(1).clamp(-2, 2)
    alpha = setup.alpha_uv * between(size * (1 - setup.suppression * activity.clamp(0, 1)), t)
    turns = (setup.alpha_width_hz * slow(2) * DT).cumsum(0)
    phase = 2 * math.pi * (setup.alpha_hz * t + between(turns, t))
    weights = 0.5 + 0.5 * torch.linspace(0, 1, setup.channels, device=device, dtype=torch.float64)
    brain = torch.outer(weights, alpha * phase.cos()).float()
    loops = few(3, setup.channels, 3)
    loops = loops / loops.norm(dim=1, keepdim=True) * setup.loop_cm2 * 1e-4 * setup.offset_mm * 1e-3
    gradient = _gradient(protocol, slices, slice_mm, t, setup, loops)
    waves = true_waves(heartbeat, total)
    waves = waves[(waves >= 0) & (waves < total)]
    pulse = torch.zeros(n, device=device, dtype=torch.float64)
    beats = torch.as_tensor(waves, device=device, dtype=torch.float64) + PULSE_DELAY_S
    strength = 1 + setup.pulse_spread * few(4, len(waves)).clamp(-2, 2)
    if len(waves):
        # Beats may overlap, so each sample takes those of the last two.
        last = torch.searchsorted(beats, t, right=True) - 1
        for back in (0, 1):
            i = last - back
            since = (t - beats[i.clamp_min(0)]) / PULSE_S
            shape = (math.pi * since).sin() ** 2 * (4 * math.pi * since).cos()
            pulse += torch.where((i >= 0) & (since < 1), strength[i.clamp_min(0)] * shape, 0.0)
    sizes = setup.pulse_uv * (1 + 0.3 * few(5, setup.channels).clamp(-2, 2))
    beaten = torch.outer(sizes, pulse).float()
    noise = torch.randn(brain.shape, generator=draw(6), device=device) * setup.noise_uv
    period = protocol.volume_s(slices) / slices
    record = {
        "simulated": "SIMULATED", "setup": asdict(setup), "seed": int(seed), "condition": condition, "slices": slices, "protocol": asdict(protocol),
        "loops_m3": loops.tolist(),
    }  # fmt: skip
    return Eeg(brain + gradient + beaten + noise, brain, gradient, beaten, alpha.float(), weights.float(), setup.rate_hz,
               tuple(i * period for i in range(protocol.volumes * slices)), tuple(waves.tolist()), record)  # fmt: skip


def _subtract(signal: Any, starts: Any, length: int, window: int) -> Any:
    """``signal`` less, in each epoch of ``length`` samples from ``starts``, the mean of the ``window`` epochs around it but itself. Epochs that leave the
    recording keep their samples."""
    import torch

    n = signal.shape[-1]
    starts = starts[(starts >= 0) & (starts + length <= n)]
    count = len(starts)
    if count < 3:
        raise ValueError(f"eeg_fmri: {count} whole epochs are too few for a mean")
    at = starts[:, None] + torch.arange(length, device=signal.device)
    epochs = signal[:, at].double()
    half = max(1, window // 2)
    i = torch.arange(count, device=signal.device)
    width = min(2 * half + 1, count)
    low = (i - half).clamp(0, count - width)
    total = epochs.new_zeros((len(epochs), count + 1, length))
    torch.cumsum(epochs, 1, out=total[:, 1:])
    mean = total[:, low + width].sub_(total[:, low]).sub_(epochs).div_(width - 1)
    out = signal.clone()
    # Epochs of a fast heart overlap: the later one keeps the shared samples.
    owner = torch.searchsorted(starts, torch.arange(n, device=signal.device), right=True) - 1
    inside = owner >= 0
    since = torch.arange(n, device=signal.device) - starts[owner.clamp_min(0)]
    inside &= since < length
    out[:, inside] -= mean[:, owner[inside], since[inside]].to(signal)
    return out


def remove_gradient(signal_uv: Any, slice_onsets_s: Sequence[float], rate_hz: float, *, window: int = 50) -> Any:  # fmt: skip
    """``(channel, sample)`` without what repeats from slice to slice: the mean of ``window`` epochs around each is taken off. Clocks that are not in step, or a slice that does
    not last a whole number of samples, leave a rest."""
    import torch

    onsets = torch.as_tensor(list(slice_onsets_s), dtype=torch.float64, device=signal_uv.device)
    if len(onsets) < 3:
        raise ValueError("eeg_fmri: needs three slices or more")
    return _subtract(signal_uv, (onsets * rate_hz).round().long(), round(float(onsets[1] - onsets[0]) * rate_hz), window)  # fmt: skip


def remove_pulse(signal_uv: Any, r_waves_s: Sequence[float], rate_hz: float, *, window: int = 20) -> Any:  # fmt: skip
    """``(channel, sample)`` without what follows every R wave: the mean of ``window`` beats around each is taken off."""
    import torch

    waves = torch.as_tensor(list(r_waves_s), dtype=torch.float64, device=signal_uv.device)
    starts = ((waves + PULSE_DELAY_S - 0.02) * rate_hz).round().long()
    return _subtract(signal_uv, starts, round((PULSE_S + 0.04) * rate_hz), window)


def alpha_course(signal_uv: Any, rate_hz: float, times_s: Any, *, alpha_hz: float = 10.0, width_hz: float = 2.0, over_s: float = 1.0) -> Any:  # fmt: skip
    """``(channel, *times_s.shape)`` microvolt: the amplitude of what lies within ``width_hz`` of ``alpha_hz``, a root mean square over ``over_s`` around each time."""
    import torch

    n = signal_uv.shape[-1]
    spectrum = torch.fft.rfft(signal_uv.double())
    hz = torch.fft.rfftfreq(n, 1 / rate_hz, device=signal_uv.device, dtype=torch.float64)
    edge = ((width_hz - (hz - alpha_hz).abs()) / 0.5 + 0.5).clamp(0, 1)
    band = torch.fft.irfft(spectrum * edge, n)
    power = torch.cat([torch.zeros_like(band[:, :1]), band.square().cumsum(1)], 1)
    centre = torch.as_tensor(times_s, device=signal_uv.device, dtype=torch.float64) * rate_hz
    half = 0.5 * over_s * rate_hz
    low, high = ((centre + d).round().long().clamp(0, n) for d in (-half, half))
    if not bool((high > low).all()):
        raise ValueError("eeg_fmri: a time lies outside the recording")
    return (2 * (power[:, high] - power[:, low]) / (high - low)).sqrt()


def expected_bold(alpha_uv: Any, hrf: HRF, times_s: Any) -> np.ndarray:
    """The course at ``times_s`` that the fall of ``alpha_uv``, given every ``functional_paradigm.DT`` from 0 s, predicts: its loss against its highest, in shares, through the response ``hrf``."""
    course = np.asarray(alpha_uv.cpu() if hasattr(alpha_uv, "cpu") else alpha_uv, np.float64)
    if course.ndim != 1 or len(course) < 2 or not course.max() > 0:
        raise ValueError("eeg_fmri: alpha_uv is one course of positive amplitudes")
    lost = 1 - course / np.quantile(course, 0.95)
    response = np.convolve(lost, hrf_kernel(hrf))[: len(lost)]
    return np.interp(np.asarray(times_s, np.float64), np.arange(len(course)) * DT, response)
