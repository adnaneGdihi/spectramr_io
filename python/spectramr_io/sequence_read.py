"""The pulses, repetitions and readouts of a parsed sequence, read once for all that ask in turn."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io._kept import Kept

__all__ = ["played_as", "read_periods", "read_roles"]

#: The files of the encodings of one phase contrast scan, as written and as played.
_READ = Kept(8)
#: Short lists, of as many files as ``flow_moments`` keeps.
_ROLES = Kept(32)


def read_roles(seq: Any) -> list[tuple[bool, bool]]:
    """``(excitation, refocusing)`` of every pulse, not to be changed."""
    return _ROLES.of(seq.native, None, lambda: _native.sequence_pulse_roles(seq.native))


def played_as(errors: Any) -> tuple:
    """What ``errors``, a ``ScannerErrors`` or None, do to the gradients, as ``sequence_periods`` takes it: nothing
    where they leave them as written."""
    if errors is None:
        return ()
    delay = tuple(v * 1e-6 for v in errors.gradient_delay_us)
    eddy = tuple((a, t * 1e-3) for a, t in errors.eddy if a)
    return (delay, eddy) if any(delay) or eddy else ()


def read_periods(
    seq: Any, field_t: float, errors: Any = None, *, full: bool = False
) -> tuple[list, list[dict], list[dict]]:
    """``(roles, periods, readouts)`` of ``_native.sequence_pulse_roles`` and ``sequence_periods``, with the
    gradients that the ``ScannerErrors`` ``errors`` play. ``full`` reads frequency offsets, as a play of full pulses
    does. All who ask share them: they are not to be changed."""
    field_t, played = float(field_t), played_as(errors)
    return _READ.of(
        seq.native,
        (field_t, played, full),
        lambda: (
            read_roles(seq),
            *_native.sequence_periods(seq.native, field_t, *played, **({"full": True} if full else {})),
        ),
    )
