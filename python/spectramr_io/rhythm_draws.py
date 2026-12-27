"""Drawn rhythms of a heart, and the R waves a scanner misses or invents. SIMULATED data."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from spectramr_io import _native
from spectramr_io.heart_rhythm import (
    SHORTEST_MS,
    Heartbeat,
    end_systoles,
    expected_stroke,
    true_waves,
)

__all__ = ["RHYTHMS", "draw_beats", "draw_triggers"]


def _variable(u: np.ndarray, n: int, given: dict) -> np.ndarray:
    """Normal intervals of the spread ``sdnn_ms`` whose successive differences have ``rmssd_ms``."""
    sdnn, rmssd = given["sdnn_ms"], given["rmssd_ms"]
    if sdnn == 0:
        return np.zeros(n)
    keep = 1.0 - rmssd**2 / (2.0 * sdnn**2)
    if not -1 < keep <= 1:
        raise ValueError(f"rmssd_ms {rmssd} is not possible with sdnn_ms {sdnn}: at most twice it")
    out = np.empty(n)
    out[0] = u[0]
    for i in range(1, n):
        out[i] = keep * out[i - 1] + math.sqrt(1 - keep**2) * u[i]
    return sdnn * np.clip(out, -3.0, 3.0)


#: The options of each rhythm and what they are unless given. ``sdnn_ms`` and ``rmssd_ms``: the short-term
#: norms of healthy adults by Nunan (2010) as table 6 of Shaffer and Ginsberg 2017
#: (doi:10.3389/fpubh.2017.00258) lists them. ``stroke``, that of an early beat over a regular one, its short
#: filling included: 23.5 of 52.9 ml in one patient, others 0.12 to 0.79; ``after_low`` and ``after_high``, the
#: range of that of the beat after the pause: 0.84 to 1.32 of an interrupted sinus beat in nine patients
#: (Contijoch 2016, doi:10.1161/CIRCEP.115.003520, table 1). ``shortest`` and ``longest`` RR over the mean: 573 and
#: 1228 of 834 ms in 16 patients with atrial fibrillation on propranolol (van den Berg 1994,
#: doi:10.1042/cs0860531, abstract). ASSUMPTIONS: ``rate`` (ectopic beats per beat), ``coupling`` (their interval
#: over the regular one), a pause that is always fully compensatory, any value of its range alike after it, and in
#: fibrillation beats that do not depend on each other.
RHYTHMS: dict[str, dict[str, float]] = {
    "regular": {},
    "variable": {"sdnn_ms": 50.0, "rmssd_ms": 42.0},
    "ectopic": {
        "sdnn_ms": 50.0, "rmssd_ms": 42.0, "rate": 0.15, "coupling": 0.6, "stroke": 23.5 / 52.9,
        "after_low": 0.84, "after_high": 1.32,
    },
    "atrial_fibrillation": {"shortest": 573 / 834, "longest": 1228 / 834},
}  # fmt: skip


#: The least ``coupling``: a beat earlier than that meets a ventricle too contracted to eject.
_EARLIEST = 0.58


def draw_beats(
    heartbeat: Heartbeat, rhythm: str, seed: int, duration_s: float, **options: float
) -> Heartbeat:
    """``heartbeat`` with beats of ``rhythm``, one of :data:`RHYTHMS`, for a scan that lasts
    ``duration_s``, waits included. Its ``rr_ms`` is the mean interval. ``options`` replace those the
    table gives the rhythm. Three beats precede the scan."""
    import torch

    if rhythm not in RHYTHMS:
        raise ValueError(f"rhythm {rhythm!r} is not one of {sorted(RHYTHMS)}")
    if unknown := set(options) - set(RHYTHMS[rhythm]):
        raise ValueError(
            f"rhythm {rhythm!r} has no option {sorted(unknown)}; known {sorted(RHYTHMS[rhythm])}"
        )
    if not (math.isfinite(duration_s) and duration_s > 0):
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if rhythm == "regular":
        return replace(heartbeat, beats_ms=(), strengths=(), kicks=(), before=0)
    given, rr, before = {**RHYTHMS[rhythm], **options}, float(heartbeat.rr_ms), 3
    if any(not (math.isfinite(v) and v >= 0) for v in given.values()):
        raise ValueError(f"rhythm {rhythm!r}: options must not be negative, got {given}")
    shortest = rr * given.get("shortest", given.get("coupling", 0.5))
    n = before + 2 + math.ceil(duration_s * 1e3 / max(min(shortest, rr), SHORTEST_MS))
    # Streams of uniform numbers, so a longer scan changes no beat it already had.
    first, second, third = (
        torch.Generator().manual_seed(_native.derive_seed(int(seed), name, []))
        for name in ("heart_rhythm", "heart_ectopy", "heart_pause")
    )
    strengths, kicks = np.ones(n), np.ones(n, bool)
    if rhythm == "atrial_fibrillation":
        low, high = given["shortest"], given["longest"]
        if not low < 1 < high:
            raise ValueError(f"atrial_fibrillation needs shortest < 1 < longest, got {low}, {high}")
        # A beta law (1, b) between the two bounds with mean 1; its spread is 0.20 of the mean.
        power = (1 - low) / (high - 1)
        u = torch.rand(n, generator=first, dtype=torch.float64).numpy()
        beats = rr * (low + (high - low) * (1 - (1 - u) ** power))
        # No atrium contracts: what it fills is missing in every stroke.
        kicks[:], strengths[:] = False, 1 - heartbeat.filling.atrial_share
    else:
        u = torch.special.ndtri(torch.rand(n, generator=first, dtype=torch.float64)).numpy()
        beats = rr + _variable(u, n, given)
        if rhythm == "ectopic":
            if not (_EARLIEST <= given["coupling"] < 1 and given["rate"] <= 0.5):
                raise ValueError(
                    f"ectopic needs coupling in [{_EARLIEST}, 1) and rate up to 0.5, got {given}"
                )
            low, high = given["after_low"], given["after_high"]
            if not low <= high:
                raise ValueError(f"ectopic needs after_low <= after_high, got {low}, {high}")
            after = low + (high - low) * torch.rand(n, generator=third, dtype=torch.float64).numpy()
            early = torch.rand(n, generator=second, dtype=torch.float64).numpy() < given["rate"]
            i = 1
            while i < n - 1:
                if early[i]:  # beat i + 1 comes early, and the pause after it makes up for it
                    whole = beats[i] + beats[i + 1]
                    beats[i] = given["coupling"] * rr
                    kicks[i] = False  # it comes before the atrium contracts
                    beats[i + 1] = whole - beats[i]
                    # The strokes are what the beats eject: what their filling does is in them.
                    one, pause, last = beats[i] / rr, beats[i + 1] / rr, beats[i - 1] / rr
                    strengths[i + 1] = given["stroke"] / expected_stroke(one, last)
                    if i + 2 < n:
                        strengths[i + 2] = after[i] / expected_stroke(pause, one)
                    i += 1
                i += 1
    beats = np.maximum(beats, SHORTEST_MS)
    return replace(
        heartbeat, beats_ms=tuple(beats.tolist()), before=before,
        strengths=() if rhythm == "variable" else tuple(strengths.tolist()),
        kicks=() if rhythm == "variable" else tuple(kicks.tolist()),
    )  # fmt: skip


def draw_triggers(
    heartbeat: Heartbeat, seed: int, duration_s: float, *, missed: float = 0.0, false: float = 0.0
) -> Heartbeat:
    """``heartbeat`` whose scanner misses the share ``missed`` of the R waves of ``duration_s`` seconds and
    takes the end of systole, where the T wave ends, for one in the share ``false`` of the beats (an
    assumption). A vectorcardiogram at 7 T missed 113 and added 76 of 4634 waves (Hamilton-Craig 2021,
    doi:10.3390/tomography7030029)."""
    import torch

    if not (0 <= missed < 1 and 0 <= false <= 1):
        raise ValueError(f"missed must lie in [0, 1) and false in [0, 1], got {missed}, {false}")
    waves = true_waves(heartbeat, duration_s)
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "heart_triggers", []))
    u = torch.rand((len(waves), 2), generator=g, dtype=torch.float64).numpy()
    late = end_systoles(heartbeat, duration_s)[u[:, 1] < false]
    seen = np.sort(np.concatenate([waves[u[:, 0] >= missed], late[np.isfinite(late)]]))
    return replace(heartbeat, triggers_s=tuple(seen.tolist()))
