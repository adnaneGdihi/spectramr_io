"""The pulses, repetitions and readouts of a parsed sequence, read once for all that ask in turn."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io._kept import Kept

__all__ = ["read_periods", "read_roles"]

#: The files of the encodings of one phase contrast scan.
_READ = Kept(4)
#: Short lists, of as many files as ``flow_moments`` keeps.
_ROLES = Kept(32)


def read_roles(seq: Any) -> list[tuple[bool, bool]]:
    """``(excitation, refocusing)`` of every pulse, not to be changed."""
    return _ROLES.of(seq.native, None, lambda: _native.sequence_pulse_roles(seq.native))


def read_periods(seq: Any, field_t: float) -> tuple[list, list[dict], list[dict]]:
    """``(roles, periods, readouts)`` of ``_native.sequence_pulse_roles`` and ``sequence_periods``. All
    who ask share them: they are not to be changed."""
    field_t = float(field_t)
    return _READ.of(
        seq.native,
        field_t,
        lambda: (
            read_roles(seq),
            *_native.sequence_periods(seq.native, field_t),
        ),
    )
