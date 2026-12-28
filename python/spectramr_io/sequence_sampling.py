"""The phase encodes a Cartesian writer plays: partial Fourier, regular undersampling with a fully
sampled centre, and the partition steps of a controlled aliasing (CAIPIRINHA) scheme."""

from __future__ import annotations

__all__ = ["caipi_steps", "sampled_rows", "whole"]


def whole(name: str, v: object, least: int = 1) -> int:
    """``v``, refused unless it is a whole number from ``least``."""
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise ValueError(f"{name} must be a whole number from {least}, got {v!r}")
    return v


def sampled_rows(
    ny: int, partial_fourier: float = 1.0, acceleration: int = 1, acs_lines: int = 0
) -> list[int]:
    """Rows of a matrix of ``ny`` lines in rising order. ``partial_fourier`` in (0.5, 1] keeps that share of
    them, leaving out the first; ``acceleration`` keeps every so many counted from the centre row ``ny // 2``;
    ``acs_lines`` rows about the centre are kept all the same."""
    step = whole("acceleration", acceleration, 1)
    centre, acs = ny // 2, whole("acs_lines", acs_lines, 0)
    if isinstance(partial_fourier, bool) or not 0.5 < partial_fourier <= 1:
        raise ValueError(f"partial_fourier must be in (0.5, 1], got {partial_fourier!r}")
    first = ny - round(partial_fourier * ny)
    if first >= centre or step > ny // 2:
        raise ValueError(
            f"partial_fourier {partial_fourier} and acceleration {step} leave no line before the "
            f"centre of {ny}"
        )
    if acs and (step == 1 or centre - acs // 2 < first or acs > ny):
        raise ValueError(
            f"acs_lines {acs} need an acceleration from 2 and must fit into the {ny - first} lines"
        )
    calibration = range(centre - acs // 2, centre - acs // 2 + acs)
    return [r for r in range(first, ny) if (r - centre) % step == 0 or r in calibration]


def caipi_steps(rows: list[int], centre: int, shift: int, every: int = 1) -> list[int]:
    """The partition step of each row, whole numbers about 0 that repeat every ``shift`` rows of ``every``:
    0 at the ``centre`` row. A step of ``1 / (shift gap)`` moves the next slice ``gap`` away by
    ``1 / (shift every)`` of the field of view."""
    whole("caipi_shift", shift, 1)
    half = shift // 2
    return [((r - centre) // every + half) % shift - half for r in rows]
