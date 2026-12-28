"""The ``fingerprinting`` family: a train of excitations whose flip angle, TR and TE change from one to the
next, each read along one spiral. What its signals look like over the train depends on T1 and T2."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io.sequence_blocks import Writer, flip_angle, raster, until
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_noncartesian import REWIND_US, spiral_waves, square
from spectramr_io.sequence_parts import whole

__all__: list[str] = []


def _each(name: str, given: float | Sequence[float], frames: int) -> list[float]:
    values = [given] * frames if isinstance(given, (int, float)) else list(given)
    if len(values) != frames:
        raise ValueError(
            f"{name} must be one value or one per flip angle ({frames}), got {len(values)}"
        )
    return [float(v) for v in values]


@_family
def _fingerprinting(
    w: Writer, *, flip_deg: Sequence[float], tr_ms: float | Sequence[float],
    te_ms: float | Sequence[float], interleaves: int, phase_deg: float | Sequence[float] | None = None,
    ti_ms: float | None = None, balanced: bool = False, shots: int = 1, recovery_ms: float = 0.0,
    edge_undersampling: float = 1.0,
) -> None:  # fmt: skip
    """Frame ``i`` has ``flip_deg[i]``, ``tr_ms[i]``, ``te_ms[i]`` and ``phase_deg[i]`` (one value serves all; without
    any, 0, or 0 and 180 in turn when ``balanced``) and reads interleaf ``i + shot``. The label ``REP`` is the
    frame. ``ti_ms`` puts an inversion that long before the first excitation. Each frame ends with whole turns across
    the slice, or ``balanced`` with no net gradient. ``shots`` trains, ``recovery_ms`` apart, together
    read every frame that many times: with ``shots = interleaves`` in full. ``te_ms`` runs to the start of
    the spiral, which is that of ``spiral``."""
    square(w, "fingerprinting")
    if not isinstance(balanced, bool):
        raise ValueError(f"balanced must be a bool, got {balanced!r}")
    flips = [flip_angle("flip_deg", a) for a in flip_deg]
    if not flips:
        raise ValueError("flip_deg holds no frame")
    tes = [raster("te_ms", v) for v in _each("te_ms", te_ms, len(flips))]
    trs = [raster("tr_ms", v) for v in _each("tr_ms", tr_ms, len(flips))]
    if phase_deg is None:
        phases = [180.0 * (i % 2) if balanced else 0.0 for i in range(len(flips))]
    else:
        phases = _each("phase_deg", phase_deg, len(flips))
    waves, nets, samples = spiral_waves(w, interleaves, edge_undersampling)
    rest = raster("recovery_ms", recovery_ms) if recovery_ms else 0
    for shot in range(whole("shots", shots)):
        if ti_ms is not None:
            middle = w.time + w.after_pulse
            w.pulse(180.0, 0.0, "i", select=False)
            w.spoiler(2, 2000)
            until(w, middle, raster("ti_ms", ti_ms) - w.after_pulse, "ti_ms")
        for i, (flip, tr, te, phase) in enumerate(zip(flips, trs, tes, phases, strict=True)):
            start, arm = w.time, (i + shot) % len(waves)
            w.pulse(flip, phase, "e")
            w.move(te - w.after_pulse, "te_ms", z=-w.half)
            w.mark(REP=i)
            w.arbitrary(*waves[arm], samples, phase_deg=phase)
            back = -nets[arm]
            w.move(
                REWIND_US,
                "the rewinder",
                x=back.real,
                y=back.imag,
                z=(0.0 if balanced else w.spoil) - w.half,
            )
            until(w, start, tr, "tr_ms")
        w.wait(rest, "recovery_ms")
