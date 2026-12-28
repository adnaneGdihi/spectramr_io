"""The table of the sequence families, which each writer enters with :func:`family`."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import fields
from functools import partial
from types import FunctionType
from typing import Any

from spectramr_io.sequence_blocks import Writer
from spectramr_io.sequence_geometry import Geometry

__all__ = ["FAMILIES", "family"]

#: Family to its options and the writer that takes them.
FAMILIES: dict[str, tuple[set[str], Callable[..., str]]] = {}
_GEOMETRY = {f.name for f in fields(Geometry)}
#: The options of the geometry that leave out phase encodes.
_LINES = {"partial_fourier", "acceleration", "acs_lines"}


def family(
    build: FunctionType | None = None, *, lines: bool = False, without: Iterable[str] = ()
) -> Callable[..., Any]:
    """Registers ``build`` under its name. ``lines``: it plays ``w.rows`` and takes the options that thin them;
    ``without`` names the options of the geometry it does not use."""
    if build is None:
        return partial(family, lines=lines, without=without)
    name = build.__name__.lstrip("_")
    geometry = _GEOMETRY - set(without) - (set() if lines else _LINES)

    def write(**options: Any) -> str:
        w = Writer(Geometry(**{k: options.pop(k) for k in geometry & set(options)}))
        build(w, **options)
        return w.text(name)

    FAMILIES[name] = ((set(inspect.signature(build).parameters) - {"w"}) | geometry, write)
    return build
