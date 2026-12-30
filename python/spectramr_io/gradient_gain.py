"""Gradients that are stronger or weaker than the file asks for. SIMULATED.

``ScannerErrors(gradient_scale_error=(-0.04, -0.06, 0.0))`` plays the x gradient 4 % and the y gradient 6 % weak. The whole
waveform of an axis is scaled, slice selection and diffusion lobes included, so the image of an axis that is weak by ``e``
is ``1 + e`` times as large, a slice excited by a weak gradient is thicker and a b-value goes as the square. The
reconstruction does not know: the trajectory ``k`` that a scan returns stays that of the file, and its ``gradient_gain`` holds what was played.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import Any

import numpy as np

from spectramr_io._kept import Kept

__all__ = ["scaled_sequence", "with_gradient_scale"]

_SCALED = Kept(8)


def scaled_sequence(seq: Any, gain: tuple[float, float, float]) -> Any:
    """``seq`` with the gradients of the x, y and z axis times ``gain``. Its ``gradient_gain`` holds the product."""
    if all(g == 1.0 for g in gain):
        return seq
    native = _SCALED.of(seq.native, tuple(gain), lambda: seq.native.scaled(list(gain)))
    total = tuple(a * b for a, b in zip(seq.gradient_gain, gain, strict=True))
    return replace(seq, native=native, gradient_gain=total)


def with_gradient_scale(run: Callable[..., Any]) -> Callable[..., Any]:
    """A scan ``(seq, maps or layers, scanner, ...)`` that serves ``ScannerErrors.gradient_scale_error``: it runs with the
    sequence that is really played, and its ``k`` is that of the file."""

    @wraps(run)
    def scanned(seq: Any, maps: Any, scanner: Any, *args: Any, **kw: Any) -> Any:
        errors = getattr(scanner, "errors", None)
        if errors is None or not any(errors.gradient_scale_error):
            return run(seq, maps, scanner, *args, **kw)
        gain = tuple(1.0 + e for e in errors.gradient_scale_error)
        rest = replace(scanner, errors=replace(errors, gradient_scale_error=(0.0, 0.0, 0.0)))
        out = run(scaled_sequence(seq, gain), maps, rest, *args, **kw)
        change: dict[str, Any] = {"gradient_gain": gain}
        if hasattr(out, "k_played"):
            change["k_played"] = out.k if out.k_played is None else out.k_played
            change["k"] = np.asarray(out.k) / np.array(gain)
        return replace(out, **change)

    return scanned
