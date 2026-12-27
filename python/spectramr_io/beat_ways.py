"""How far blood moves over the beats of a heart, regular or not. SIMULATED.

**The speed in an irregular beat.** ``heart_rhythm`` gives each beat its stroke and the length of its systole.
The volume that passes a vessel in systole is that of a regular beat times the stroke, so the speed there is
scaled with the stroke over the ratio of the systoles; in diastole with the stroke alone. ASSUMPTION: the paper
behind the stroke (Ko 2005, doi:10.3346/jkms.2005.20.1.20) measured the PEAK VELOCITY of the ejection against
the intervals before it. Here the volume follows that law, so the peak differs from the paper's by the ratio
of the systoles: after a short interval systole is shorter, and the peak higher than the paper's.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from spectramr_io.heart_rhythm import END_SYSTOLE, Heartbeat, _beats

__all__ = ["BeatClock", "paces"]


@lru_cache(maxsize=16)
def paces(h: Heartbeat, frames: int) -> np.ndarray:
    """``(beat, frame)``: the speed in every frame of the beats of an irregular rhythm over that of a regular
    beat. A frame that holds the end-systole keeps the volume of its two parts."""
    b, usual = _beats(h), h.rr_ms * 1e-3
    edges = np.arange(frames + 1) / frames
    early = np.clip(END_SYSTOLE - edges[:-1], 0.0, 1.0 / frames) * usual
    late = usual / frames - early
    systole = (b["systole"] / (END_SYSTOLE * usual))[:, None]
    diastole = ((b["rr"] - b["systole"]) / ((1.0 - END_SYSTOLE) * usual))[:, None]
    lasts = late * diastole
    out = b["stroke"][:, None] * (early + lasts) / (early * systole + lasts)
    out.setflags(write=False)
    return out


class BeatClock:
    """The real beats of an irregular rhythm for ``back_s`` seconds before the middle of ``frame`` in ``beat``;
    before the list every beat was regular. Both may be arrays ``(state,)``, an axis in front of all that is given back."""

    def __init__(self, h: Heartbeat, frames: int, beat: Any, frame: Any, back_s: float) -> None:
        b, usual = _beats(h), h.rr_ms * 1e-3
        n = len(b["rr"])
        self.early = early = math.ceil((back_s + usual) / usual)
        # Beats plus share against seconds is straight between R waves and end-systoles.
        beats = np.arange(-early, n + 1) - h.before
        waves = np.concatenate([b["waves"][0] - usual * np.arange(early, 0, -1), b["waves"]])
        systole = np.concatenate([np.full(early, END_SYSTOLE * usual), b["systole"]])
        knots = np.stack([beats[:-1], beats[:-1] + END_SYSTOLE], 1).ravel()
        knots = np.append(knots, beats[-1])
        clock = np.append(np.stack([waves[:-1], waves[:-1] + systole], 1).ravel(), waves[-1])
        self.edges = np.arange((n + early) * frames + 1) / frames - early - h.before
        # The speed is constant between the edges of the frames, in time and so over a knot too.
        self.at = np.interp(self.edges, knots, clock)
        at_frame = (beat + early + h.before) * frames + frame
        self.now = (self.at[at_frame] + self.at[at_frame + 1])[..., None] / 2
        self.pace = np.concatenate([np.ones((early, frames)), paces(h, frames)])
        self.stroke = np.concatenate([np.ones(early), b["stroke"]])
        self.first = -early - h.before

    def way(self, speed: np.ndarray, back: np.ndarray) -> np.ndarray:
        """The integral of ``speed`` ``(beat, frame)`` over the last ``back`` seconds."""
        total = np.concatenate([[0.0], np.cumsum(speed.ravel() * np.diff(self.at))])
        return np.interp(self.now, self.at, total) - np.interp(self.now - back, self.at, total)

    def beats(self, back: np.ndarray) -> tuple[Any, Any]:
        """The share of its beat ``back`` seconds ago, and the stroke of that beat."""
        passed = np.interp(self.now - back, self.at, self.edges) - self.first
        beat = np.minimum(np.floor(passed).astype(int), len(self.stroke) - 1)
        return passed - beat, self.stroke[beat]
