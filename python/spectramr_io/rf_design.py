"""Slice-selective RF pulses by the Shinnar-Le Roux transform (Pauly, Le Roux, Nishimura and
Macovski, IEEE TMI 10:53, 1991), and multiband pulses from them. Design only, on the host.

The pulse is a train of samples ``rf_hz`` (complex, gamma B1 / 2 pi) of ``dt_s`` each; its spectrum of
rotations is a polynomial pair ``(alpha, beta)``. Here the beta polynomial is designed as a low-pass
filter from the ripple asked of the magnetisation, alpha follows as the minimum-phase partner, and the
samples are peeled off by the inverse recursion. It says nothing about SAR, peak B1 limits or what a
transmitter can play."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["RFPulse", "adiabatic_pulse", "caipi_phases", "multiband", "schroeder_phases", "slr_pulse"]

#: Kind to its flip angle in degrees; None: the caller's.
_KINDS = {"small_tip": None, "excitation": 90.0, "inversion": 180.0, "refocusing": 180.0}
_PHASES = ("linear", "minimum", "maximum")


@dataclass(frozen=True)
class RFPulse:
    """``passband_hz`` and ``stopband_hz`` are the edges from the centre of the profile."""

    rf_hz: np.ndarray
    dt_s: float
    flip_deg: float
    passband_hz: float
    stopband_hz: float

    @property
    def duration_s(self) -> float:
        return self.dt_s * len(self.rf_hz)


def _ripples(kind: str, d1: float, d2: float) -> tuple[float, float]:
    """The ripples of beta for the ripples of the magnetisation (Pauly et al., table I)."""
    return {
        "small_tip": (d1, d2),
        "excitation": (math.sqrt(d1 / 2), d2 / math.sqrt(2)),
        "inversion": (d1 / 8, math.sqrt(d2 / 2)),
        "refocusing": (d1 / 4, math.sqrt(d2)),
    }[kind]


def _transition(d1: float, d2: float) -> float:
    """Time-bandwidth times the fractional transition width of an equiripple low-pass (Pauly et al.,
    after Herrmann, Rabiner and Chan, 1973)."""
    a, b = math.log10(d1), math.log10(d2)
    return (5.309e-3 * a * a + 7.114e-2 * a - 4.761e-1) * b - (
        2.66e-3 * a * a + 5.941e-1 * a + 4.278e-1
    )


def _exchange(error: np.ndarray, edge: int, keep: int) -> list[int]:
    """``keep`` local extrema of ``error`` with alternating signs, the largest ones; ``edge`` is
    the first point of the second band."""
    size = np.abs(error)
    # Peaks of the signed error: every run of one sign then offers its largest point.
    signed = np.where(error > 0, 1.0, -1.0)
    mid = error[1:-1] * signed[1:-1]
    inner = (mid >= error[:-2] * signed[1:-1]) & (mid >= error[2:] * signed[1:-1])
    ends = {0, edge - 1, edge, len(error) - 1}
    picked: list[int] = []
    for i in sorted(ends.union((np.flatnonzero(inner) + 1).tolist())):
        if picked and (error[i] > 0) == (error[picked[-1]] > 0):
            if size[i] > size[picked[-1]]:
                picked[-1] = i
        else:
            picked.append(i)
    while len(picked) > keep:
        low = int(np.argmin(size[picked]))
        if len(picked) == keep + 1 or low in (0, len(picked) - 1):
            picked.pop(0 if size[picked[0]] < size[picked[-1]] else -1)
        else:  # an inner extremum leaves with a neighbour, or the signs would not alternate
            low -= int(size[picked[low - 1]] < size[picked[low + 1]])
            del picked[low : low + 2]
    return picked


def _interpolated(
    x: np.ndarray, nodes: np.ndarray, values: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """The polynomial through ``(nodes, values)`` at ``x``, ``w`` its barycentric weights."""
    gap = x[:, None] - nodes[None]
    with np.errstate(divide="ignore", invalid="ignore"):  # the exchange then fails by name
        terms = w / gap
        out = terms @ values / terms.sum(1)
    for i in np.flatnonzero(~np.isfinite(out)):  # on a node the terms are infinite
        out[i] = values[gap[i] == 0][0] if (gap[i] == 0).any() else out[i]
    return out


def _weights(x: np.ndarray) -> np.ndarray:
    """``1 / prod(x_k - x_j)``, scaled to a largest size of 1 (the products under- and overflow)."""
    gap = x[:, None] - x[None]
    np.fill_diagonal(gap, 1.0)
    log = -np.log(np.abs(gap)).sum(1)
    return np.prod(np.sign(gap), axis=1) * np.exp(log - log.max())


def _lowpass(n: int, passes: float, stops: float, d1: float, d2: float) -> tuple[np.ndarray, float]:
    """``(taps, level)`` of :func:`_remez`."""
    return _remez(n, passes, stops, d1, d2)[:2]


def _remez(
    n: int, passes: float, stops: float, d1: float, d2: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """``(taps, level, extrema)``: ``n`` symmetric taps with response 1 below ``passes`` and 0 above
    ``stops`` (cycles per sample) and the least largest error, ``level`` times ``d1`` and ``d2``, by
    the Remez exchange with barycentric interpolation (McClellan, Parks and Rabiner, 1973)."""
    top = 0.5 if n % 2 else 0.5 - 0.25 / n  # an even length is 0 at half the sampling rate
    count = 16 * n
    low = max(int(count * passes / (passes + top - stops)), n // 2)
    f = np.concatenate([np.linspace(0, passes, low), np.linspace(stops, top, count - low)])
    want = (np.arange(count) < low).astype(float)
    weight = np.where(want > 0, 1.0 / d1, 1.0 / d2)
    # An even length is cos(pi f) times a cosine polynomial, in x = cos(2 pi f).
    factor = np.ones_like(f) if n % 2 else np.cos(np.pi * f)
    want, weight = want / factor, weight * factor
    terms = (n + 1) // 2
    x = np.cos(2 * np.pi * f)
    # The first reference: points in each band in proportion to its width, spaced as the extrema
    # of the design of half the length, which a long design needs to converge.
    first_band = max(2, round((terms + 1) * passes / (passes + top - stops)))
    coarse = _remez((n + 1) // 2 | 1, passes, stops, d1, d2)[2] if terms > 64 else None
    if coarse is not None:
        first_band = round((terms + 1) * np.mean(coarse <= passes + 1e-9))
    at = []
    for a, b, m in ((0, low - 1, first_band), (low, count - 1, terms + 1 - first_band)):
        if coarse is None:
            at += np.round(np.linspace(a, b, m)).astype(int).tolist()
            continue
        part = coarse[(coarse >= f[a] - 1e-9) & (coarse <= f[b] + 1e-9)]
        spread = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(part)), part)
        at += np.clip(np.searchsorted(f, spread), a, b).tolist()
    at = sorted(set(at))
    at += sorted(set(range(count)) - set(at))[: terms + 1 - len(at)]
    at.sort()
    for _ in range(100):
        sign = (-1.0) ** np.arange(terms + 1)
        w = _weights(x[at])
        level = (w @ want[at]) / (w @ (sign / weight[at]))
        values = want[at] - sign * level / weight[at]
        # The first ``terms`` points fix the polynomial; their weights drop the last one.
        first = w[:-1] * (x[at[:-1]] - x[at[-1]])
        error = (want - _interpolated(x, x[at[:-1]], values[:-1], first)) * weight
        if np.abs(error).max() <= abs(level) * (1 + 1e-4):
            break
        picked = _exchange(error, low, terms + 1)
        if len(picked) != terms + 1:
            raise ValueError("the filter design lost an extremum; widen tbw or the ripples")
        at = picked
    else:
        raise ValueError("the filter design did not converge; widen tbw or the ripples")
    # Cosine coefficients from the polynomial at the Chebyshev points, an orthogonal system.
    angle = np.pi * (np.arange(terms) + 0.5) / terms
    samples = _interpolated(np.cos(angle), x[at[:-1]], values[:-1], first)
    c = np.cos(np.outer(angle, np.arange(terms))).T @ samples * 2 / terms
    c[0] /= 2
    if n % 2:
        return np.concatenate([c[:0:-1] / 2, c[:1], c[1:] / 2]), abs(level), f[at]
    # cos(pi f) cos(2 pi f k) splits into the half-integer orders k - 1/2 and k + 1/2.
    b = c / 2
    b[0] += c[0] / 2
    b[:-1] += c[1:] / 2
    return np.concatenate([b[::-1] / 2, b / 2]), abs(level), f[at]


def _minimum_phase(magnitude: np.ndarray, n: int) -> np.ndarray:
    """``n`` coefficients of the minimum-phase polynomial of ``magnitude`` on a full circle of
    frequencies, by the folded cepstrum."""
    size = len(magnitude)
    cep = np.fft.ifft(np.log(np.maximum(magnitude, 1e-7)))
    fold = np.zeros(size)
    fold[0] = fold[size // 2] = 1.0
    fold[1 : size // 2] = 2.0
    return np.fft.ifft(np.exp(np.fft.fft(cep * fold)))[:n]


def _samples(beta: np.ndarray) -> np.ndarray:
    """The inverse SLR recursion: the rotation (rad, complex with the RF phase) of each sample."""
    size = 1 << math.ceil(math.log2(len(beta) * 32))
    b_w = np.abs(np.fft.fft(beta, size))
    alpha = _minimum_phase(np.sqrt(np.maximum(1.0 - b_w**2, 0.0)), len(beta))
    a, b = alpha.astype(complex), beta.astype(complex)
    out = np.zeros(len(b), complex)
    for j in range(len(b) - 1, -1, -1):
        ratio = b[0] / a[0]
        half = math.atan(abs(ratio))
        turn = -1j * ratio / abs(ratio) if abs(ratio) > 0 else 1.0
        out[j] = 2 * half * turn
        c, s = math.cos(half), 1j * turn * math.sin(half)
        a, b = (c * a + np.conj(s) * b)[:-1], (c * b - s * a)[1:]
    return out


def slr_pulse(
    kind: str, *, samples: int, duration_ms: float, tbw: float, phase: str = "linear",
    d1: float = 0.01, d2: float = 0.01, flip_deg: float | None = None,
) -> RFPulse:  # fmt: skip
    """A pulse of ``kind`` ``small_tip``, ``excitation`` (90), ``inversion`` or ``refocusing`` (180)
    of bandwidth ``tbw / duration``. ``d1`` and ``d2`` are the ripples of the magnetisation in and
    outside the slice: of Mxy (excitation and small tip), of Mz (inversion), of the crushed spin
    echo's amplitude (refocusing).

    ``phase`` is that of the beta polynomial: ``linear`` (a symmetric pulse), ``minimum`` or
    ``maximum`` (sharper for the same ripples; one is the other reversed in time, ``minimum`` having
    its main lobe late, where an excitation needs the least rephasing)."""
    if kind not in _KINDS:
        raise ValueError(f"unknown pulse kind {kind!r}; known: {sorted(_KINDS)}")
    if phase not in _PHASES:
        raise ValueError(f"unknown phase {phase!r}; known: {list(_PHASES)}")
    if (kind == "small_tip") != (flip_deg is not None):
        raise ValueError("flip_deg is for small_tip, which needs it")
    flip = _KINDS[kind] if flip_deg is None else float(flip_deg)
    if not (0 < flip <= (30.0 if kind == "small_tip" else 180.0)):
        raise ValueError(f"a small_tip flip_deg must be in (0, 30], got {flip_deg}")
    if not (isinstance(samples, int) and 16 <= samples <= 1024):
        raise ValueError(f"samples must be a whole number from 16 to 1024, got {samples!r}")
    if not (duration_ms > 0 and tbw >= 1 and 0 < d1 < 0.2 and 0 < d2 < 0.2):
        raise ValueError("duration_ms must be positive, tbw from 1, d1 and d2 in (0, 0.2)")
    e1, e2 = _ripples(kind, d1, d2)
    linear = phase == "linear"
    wide = _transition(e1, e2) if linear else _transition(2 * e1, e2**2 / 2) / 2
    length = samples if linear else 2 * samples - 1
    ripple = (e1, e2) if linear else (2 * e1, e2**2 / 2)
    # The formula for the width is approximate: widen until the ripple asked is met.
    for _ in range(40):
        passes, stops = (tbw - wide) / (2 * samples), (tbw + wide) / (2 * samples)
        if not (passes > 0 and stops < 0.5):
            raise ValueError(
                f"tbw {tbw} must exceed the transition width {wide:.2f} of these ripples and stay "
                f"under {samples - wide:.0f} for {samples} samples"
            )
        h, level = _lowpass(length, passes, stops, *ripple)
        if level <= 1.0:
            break
        wide *= 1.04
    else:
        raise ValueError("no transition width gives these ripples; widen d1 and d2")
    if not linear:
        size = 1 << math.ceil(math.log2(samples * 64))
        centred = np.roll(np.pad(h, (0, size - len(h))), 1 - samples)
        response = np.fft.fft(centred).real
        floor = max(0.0, -response.min()) + 1e-9
        h = _minimum_phase(np.sqrt((response + floor) / (1 + floor)), samples).real
    beta = h * math.sin(math.radians(flip) / 2)
    peak = np.abs(np.fft.fft(beta, 16 * samples)).max()
    if peak > 0.99999:
        beta *= 0.99999 / peak
    turns = _samples(beta)
    if phase == "maximum":
        turns = turns[::-1].copy()
    dt = duration_ms * 1e-3 / samples
    hz = 1.0 / (duration_ms * 1e-3)
    return RFPulse(turns / (2 * np.pi * dt), dt, flip, (tbw - wide) / 2 * hz, (tbw + wide) / 2 * hz)


def schroeder_phases(bands: int) -> np.ndarray:
    """``-pi k (k - 1) / bands`` radians for band ``k = 1..bands``: the phases of a low peak factor
    for equally spaced, equal tones (Schroeder, IEEE Trans. Inf. Theory 16:85, 1970)."""
    k = np.arange(1, bands + 1)
    return -np.pi * k * (k - 1) / bands


def caipi_phases(bands: int, shift: int, shot: int) -> np.ndarray:
    """``2 pi k shot / shift`` radians for band ``k = 0..bands - 1``: played on the excitation of line ``shot``
    they move band ``k`` by ``k / shift`` of the field of view along the phase-encode axis."""
    if not all(isinstance(v, int) for v in (bands, shift, shot)) or bands < 1 or shift < 1:
        raise ValueError(f"bands and shift must be whole numbers from 1, got {bands}, {shift}")
    return 2 * np.pi * (np.arange(bands) * shot % shift) / shift


def adiabatic_pulse(
    kind: str, *, samples: int, duration_ms: float, bandwidth_hz: float, peak_hz: float,
    cutoff: float = 0.01,
) -> RFPulse:  # fmt: skip
    """A hyperbolic secant ``peak sech(beta t)^(1 + i mu)`` of ``kind`` ``inversion`` or ``refocusing``. Its frequency
    sweeps ``-mu beta tanh(beta t)`` over ``bandwidth_hz``; ``cutoff`` is the amplitude at its ends over
    the peak, which sets ``beta``. Above a B1 of about ``sqrt(mu) beta / 2 pi`` Hz (``peak_hz`` below that is
    refused) the flip angle no longer follows B1. A single one refocuses with a phase that varies through the slice."""
    if kind not in ("inversion", "refocusing"):
        raise ValueError(f"unknown adiabatic kind {kind!r}; known: ['inversion', 'refocusing']")
    if not (isinstance(samples, int) and 16 <= samples <= 65536):
        raise ValueError(f"samples must be a whole number from 16 to 65536, got {samples!r}")
    if not (duration_ms > 0 and bandwidth_hz > 0 and peak_hz > 0 and 0 < cutoff < 0.5):
        raise ValueError("duration_ms, bandwidth_hz and peak_hz must be positive, cutoff in (0, 0.5)")
    span = duration_ms * 1e-3
    beta = 2 * math.acosh(1 / cutoff) / span
    mu = math.pi * bandwidth_hz / beta
    least = math.sqrt(mu) * beta / (2 * math.pi)
    if peak_hz < least:
        raise ValueError(f"peak_hz {peak_hz:g} is not adiabatic; this pulse needs {least:.0f} Hz")
    if bandwidth_hz * span / samples > 0.5:
        raise ValueError("the samples are too long for bandwidth_hz; raise samples")
    t = ((np.arange(samples) + 0.5) / samples - 0.5) * span
    shape = 1 / np.cosh(beta * t)
    rf = peak_hz * shape * np.exp(1j * mu * np.log(shape))
    edge = beta / math.pi  # how fast the profile falls from 1 to 0
    half = bandwidth_hz / 2
    return RFPulse(rf, span / samples, 180.0, max(0.0, half - edge), half + edge)


def multiband(pulse: RFPulse, offsets_hz: object, phases: object = "schroeder") -> RFPulse:
    """The sum of ``pulse`` shifted to each of ``offsets_hz`` (slices at ``offset / (gamma G)``),
    with band phases ``schroeder`` or ``zero`` about the pulse's centre, or one phase in radians per
    band, such as ``schroeder_phases(n) + caipi_phases(n, shift, shot)``.

    The sum of pulses is exact only in the small-tip limit: at large flip angles neighbouring bands
    disturb each other, so simulate the result. Peak B1 grows with the number of bands."""
    offsets = np.asarray(offsets_hz, dtype=float)
    if offsets.ndim != 1 or len(offsets) < 2:
        raise ValueError("offsets_hz must be a list of at least two frequencies")
    if np.diff(np.sort(offsets)).min() < 2 * pulse.stopband_hz:
        raise ValueError("the bands overlap: offsets must be 2 stopband_hz apart")
    if np.abs(offsets).max() + pulse.stopband_hz > 0.5 / pulse.dt_s:
        raise ValueError("a band lies beyond what the samples of the pulse can play")
    table = {"schroeder": schroeder_phases(len(offsets)), "zero": np.zeros(len(offsets))}
    if isinstance(phases, str):
        if phases not in table:
            raise ValueError(f"unknown phases {phases!r}; known: {sorted(table)}")
        phase = table[phases]
    else:
        phase = np.asarray(phases, dtype=float)
        if phase.shape != offsets.shape or not np.isfinite(phase).all():
            raise ValueError(f"phases needs one finite angle per band, {len(offsets)}")
    t = (np.arange(len(pulse.rf_hz)) + 0.5) * pulse.dt_s - pulse.duration_s / 2
    tones = np.exp(1j * (2 * np.pi * np.outer(t, offsets) + phase)).sum(1)
    return RFPulse(
        pulse.rf_hz * tones, pulse.dt_s, pulse.flip_deg, pulse.passband_hz, pulse.stopband_hz
    )
