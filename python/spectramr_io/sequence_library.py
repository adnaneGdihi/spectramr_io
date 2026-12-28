"""Pulseq writers of the common sequence families, one registered function each.

``write_sequence(family, **options)`` returns the text of a signed 1.5.0 ``.seq`` file, which
``read_pulseq`` loads and ``scanner_twin.play`` plays. Every family takes the options of
:class:`~spectramr_io.sequence_blocks.Geometry` (``matrix``, ``fov_mm``, ``slice_mm``, ``dwell_us``,
``pulse_ms``, gradient limits) and its own; :func:`family_options` lists them. An option a family does
not have is refused by name, and so is a timing the gradients cannot play.

``radial`` and ``spiral`` (``sequence_noncartesian``) need a gridding NUFFT; the other families
sample the full Cartesian matrix. Pulses are slice selective, crushers and spoilers whole
turns across the slice (of a 3-D fast spin echo: across a partition). ``dummies`` repetitions precede the first line; by default they last 3 s.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from typing import Any

# Each module enters its families into the table.
from spectramr_io import (  # noqa: F401
    sequence_cardiac,
    sequence_cartesian,
    sequence_diffusion,
    sequence_echo_planar,
    sequence_fingerprint,
    sequence_flow,
    sequence_labelling,
    sequence_multi_echo,
    sequence_multislice,
    sequence_noncartesian,
    sequence_prepared,
    sequence_ultrashort,
)
from spectramr_io._kept import Kept, frozen
from spectramr_io.pulseq import PulseqSequence, read_pulseq
from spectramr_io.sequence_limits import SequenceLimits, refuse_beyond
from spectramr_io.sequence_options import choice
from spectramr_io.sequence_registry import FAMILIES

__all__ = ["families", "family_options", "parsed_sequence", "write_sequence"]

_PARSED = Kept(32)


def families() -> tuple[str, ...]:
    """The names ``write_sequence`` takes."""
    return tuple(sorted(FAMILIES))


def family_options(family: str) -> tuple[str, ...]:
    """The options of ``family``."""
    choice("sequence family", family, FAMILIES)
    return tuple(sorted(FAMILIES[family][0]))


def write_sequence(family: str, *, limits: SequenceLimits | None = None, **options: Any) -> str:
    """The text of a ``.seq`` file of ``family``. With ``limits`` a file beyond them is refused by name
    (``sequence_limits``: research estimates, not a safety check)."""
    known = family_options(family)
    if unknown := sorted(set(options) - set(known)):
        raise ValueError(f"{family} has no option {unknown}; it takes {list(known)}")
    text = FAMILIES[family][1](**options)
    if limits is not None:
        refuse_beyond(text, limits)
    return text


def _typed(value: Any) -> Any:
    """``value`` as part of a key that tells 1 from 1.0 and True, which some options refuse."""
    if isinstance(value, (list, tuple)):
        return tuple(_typed(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        return type(value), tuple(_typed(getattr(value, f.name)) for f in fields(value))
    return type(value), frozen(value)


def parsed_sequence(family: str, *, ideal_spoiling: bool = False, **options: Any) -> PulseqSequence:
    """``read_pulseq`` of :func:`write_sequence`. The last few files are kept, so that scans of one
    protocol also share what is kept of a parsed sequence, such as the plan of a play."""
    key = family, ideal_spoiling, tuple((name, _typed(options[name])) for name in sorted(options))
    make = lambda: read_pulseq(  # noqa: E731
        write_sequence(family, **options).encode(), ideal_spoiling=ideal_spoiling
    )
    kept = _PARSED.of(None, key, make)
    return replace(kept, definitions=dict(kept.definitions))
