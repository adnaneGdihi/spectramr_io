"""One table per scanner of what a simulation gets right, by how much it is off, and what was not tested.

A figure is a number of the real scan and the same number of its simulation. What was fitted to the
scan and then compared with it proves nothing, so it is marked ``set`` and never counts as agreement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["Comparison", "Figure"]

_KINDS = ("ratio", "difference")


@dataclass(frozen=True)
class Figure:
    """``kind="ratio"`` compares ``simulated / real - 1`` with ``tolerance``, ``"difference"`` compares
    ``simulated - real`` in the unit. ``spread`` is how far repeats of the real scan lie apart (one
    standard deviation, in the unit): a deviation within twice that is no fault of the simulator.
    ``fitted`` says that the simulator was given this value from the same scan. ``untested`` is the
    reason why there is no pair of numbers."""

    name: str
    real: float | None = None
    simulated: float | None = None
    unit: str = ""
    tolerance: float = 0.1
    kind: str = "ratio"
    spread: float | None = None
    fitted: bool = False
    untested: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"figure {self.name!r}: kind must be one of {_KINDS}")
        if not (math.isfinite(self.tolerance) and self.tolerance > 0):
            raise ValueError(f"figure {self.name!r}: tolerance must be positive")
        missing = self.real is None or self.simulated is None
        if missing != (self.untested is not None):
            raise ValueError(
                f"figure {self.name!r}: give real and simulated, or say in untested why not"
            )
        if any(v is not None and not math.isfinite(v) for v in (self.real, self.simulated)):
            raise ValueError(f"figure {self.name!r}: a value is not finite")
        if not missing and self.kind == "ratio" and self.real == 0:
            raise ValueError(f"figure {self.name!r}: a ratio needs a real value other than 0")

    @property
    def deviation(self) -> float | None:
        """Relative for ``"ratio"``, in the unit for ``"difference"``."""
        if self.real is None or self.simulated is None:
            return None
        gap = self.simulated - self.real
        return gap / abs(self.real) if self.kind == "ratio" else gap

    @property
    def status(self) -> str:
        """``agrees``, ``off``, ``set`` or ``not tested``."""
        if self.deviation is None:
            return "not tested"
        if self.fitted:
            return "set"
        room = 2.0 * (self.spread or 0.0)
        if self.kind == "ratio":
            room /= abs(self.real or 1.0)
        return "agrees" if abs(self.deviation) <= max(self.tolerance, room) else "off"


@dataclass(frozen=True)
class Comparison:
    """The figures of one scanner. ``source`` names the data and ``simulator`` the version that was compared,
    so that a later run of the same comparison can be held against this one."""

    scanner: str
    source: str
    simulator: str
    figures: tuple[Figure, ...]

    def __post_init__(self) -> None:
        names = [f.name for f in self.figures]
        if len(set(names)) != len(names):
            raise ValueError("Comparison: a figure comes twice")
        object.__setattr__(self, "figures", tuple(self.figures))

    def record(self) -> dict[str, Any]:
        """Plain values for a JSON file."""
        rows = [f.__dict__ | {"deviation": f.deviation, "status": f.status} for f in self.figures]
        return {
            "scanner": self.scanner, "source": self.source, "simulator": self.simulator,
            "simulated": True, "figures": rows,
        }  # fmt: skip

    def markdown(self) -> str:
        """The table, one line per figure in the order given."""

        def number(v: float | None) -> str:
            return "-" if v is None else f"{v:.3g}"

        lines = [
            f"## {self.scanner}", "", f"Data: {self.source}. Simulator: {self.simulator}.", "",
            "| Figure | Unit | Real | Simulated | Off by | Repeats | Status |",
            "|---|---|---|---|---|---|---|",
        ]  # fmt: skip
        for f in self.figures:
            d = f.deviation
            off = "-" if d is None else (f"{100 * d:+.1f} %" if f.kind == "ratio" else f"{d:+.3g}")
            status = f"{f.status}: {f.untested}" if f.untested else f.status
            row = (f.name, f.unit or "1", number(f.real), number(f.simulated), off)
            lines.append(f"| {' | '.join(row)} | {number(f.spread)} | {status} |")
        return "\n".join(lines) + "\n"
