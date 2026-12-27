"""About how far a cine is off for what its lines forget: where the tissue was, and the lines before. Values
measured against scans that forget nothing (docs/patient-twin.md)."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["history_error", "order_error"]

#: Mean error of an image, of a balanced sequence and of a spoiled one, because each line is that of a patient
#: who was always in its state, at so many mm of motion through a slice of 8 mm over a breath of 4.5 s: against
#: particles that keep their magnetisation, heart rate 71/min.
_THROUGH = (0.0, 4.0, 8.0)
_HISTORY = {True: (0.015, 0.056, 0.125), False: (0.002, 0.049, 0.113)}


#: Relative error of k-space because each line is taken as repeated for ever, as measured (docs/patient-twin.md):
#: balanced or not, B0 across the bore or not (None: either), at most so many lines, at least so many ms of TR,
#: and the error with the lines in order, as a comb of up to 4 and in segments of 8 or more. It grows with the
#: lines and with a shorter TR, so nothing is said beyond.
_ORDER = (
    (True, False, 48, 3.4, (0.0014, 0.0014, 0.0014)),
    (True, True, 48, 3.4, (0.0016, 0.002, 0.0028)),
    (True, True, 96, 5.0, (0.0025, 0.0035, 0.0061)),
    (False, None, 48, 8.0, (0.006, 0.006, 0.006)),
    (False, None, 96, 8.0, (0.0066, 0.0181, 0.0112)),
)


def history_error(through_mm: float, balanced: bool) -> float:
    """About how far, relative, an image of a cine is off that of a patient whose tissue remembers where it
    was, for a motion of ``through_mm`` through the slice; past 8 mm by the last slope. An estimate from one
    phantom (docs/patient-twin.md), not a bound."""
    known = _HISTORY[balanced]
    if through_mm > _THROUGH[-1]:
        slope = (known[-1] - known[-2]) / (_THROUGH[-1] - _THROUGH[-2])
        return known[-1] + slope * (through_mm - _THROUGH[-1])
    return float(np.interp(through_mm, _THROUGH, known))


def order_error(
    scanner: Any,
    balanced: bool,
    lines: int,
    tr_s: float,
    step: int,
    views: int | None,
    offset_mm: float = 0.0,
) -> tuple[float | None, str]:
    """About how far k-space is off because a line remembers the one before, and the case it was measured in;
    None outside of what was."""
    errors = scanner.errors
    bend = errors is not None and errors.gradient_nonlinearity is not None
    eddy = errors is not None and any(a for a, _ in errors.eddy)
    if not (scanner.concomitant or bend or eddy):
        return 0.0, "no error of the scanner that a line remembers"
    across = bool(scanner.concomitant and scanner.b0_axis != "z")
    if scanner.concomitant and balanced and not across and offset_mm:
        return None, "not measured off the isocentre with B0 along the bore"
    order = min(step - 1, 1) if views is None else 2
    if step <= 4 and (views is None or views >= 8):
        for flat, side, most, least, found in _ORDER:
            if (
                flat == balanced
                and side in (None, across)
                and lines <= most
                and tr_s * 1e3 >= least
            ):
                return found[order], f"measured at {most} lines, TR {least:g} ms"
    return None, "not measured with so many lines, so short a TR or this order of the lines"
