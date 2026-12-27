"""One slice in many states, such as the phases of a beating heart, played together.

The states share their scanner, their coils and most of their cells. The coherences of the sequence are
followed once, the images that stand for the cells (``scanner_tissue_fit``) are fitted once to every pair
of a place and a material that some state holds, and each state takes its own transforms of them.
SIMULATED data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr_io.contrast_signal import require_contrast
from spectramr_io.pulseq import PulseqSequence

__all__ = ["play_states"]


def play_states(
    seq: PulseqSequence,
    states: Sequence[Any],
    scanner: Any,
    *,
    matrix: tuple[int, int],
    method: str = "tissues",
    min_amplitude: float = 1e-4,
    offset_mm: float = 0.0,
    readouts: list[bool] | None = None,
    threads: int | None = None,
) -> Any:
    """``scanner_twin.play`` of every one of ``states``, maps on one grid, without noise: ``signal`` is
    ``(state, coil, sample)`` and the rest that of any of them. ``method="cells"`` plays them one by one
    in the engine of the cells, slower and the reference. Refused: flowing blood, slabs."""
    import torch

    from spectramr_io.scanner_twin import play
    from spectramr_io.scanner_volume import play_slice
    from spectramr_io.tissue_maps import Slab

    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    states = list(states)
    if not states:
        raise ValueError("play_states needs a state")
    first = states[0]
    for maps in states:
        require_contrast(maps, seq)
        if isinstance(maps, Slab) or getattr(maps, "flow", None) is not None:
            raise ValueError(
                "play_states: use patient_motion.play_moving for flowing blood and scan_moving_volume for slabs"
            )
        same = (maps.pd.shape, maps.pd.device, maps.fov_mm, maps.slice_mm, maps.field_t)
        if same != (first.pd.shape, first.pd.device, first.fov_mm, first.slice_mm, first.field_t):
            raise ValueError("play_states: the states must share their grid, device and field")
    if scanner.digitiser is not None:
        raise ValueError("play_states: the converter reads a whole scan; digitise its samples")
    given = {
        "matrix": (int(matrix[0]), int(matrix[1])), "noise_seed": None, "min_amplitude":
        float(min_amplitude), "offset_mm": float(offset_mm), "readouts": readouts,
        "threads": threads, "method": method, "t2_prime_ms": None,
    }  # fmt: skip
    if method == "tissues":
        return play_slice(seq, first, scanner, states=states, **given)
    from dataclasses import replace

    each = [play(seq, maps, scanner, **given) for maps in states]
    return replace(each[0], signal=torch.stack([p.signal for p in each]))
