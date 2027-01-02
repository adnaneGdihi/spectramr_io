"""What a host framework may supply to :mod:`spectramr_io.subjects`; each has a standalone default."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

__all__ = ["register", "seed"]

_DEFAULTS: dict[str, Callable[..., Any]] = {
    # The run's root seed of the per-sample draws, None when the host has none.
    "plan_root": lambda: None,
    # The CPUs a loader's worker threads are pinned to; empty: not pinned.
    "worker_cpus": lambda: (),
    # Told which dataset indices a pass is about to read (file staging).
    "note_pass": lambda dataset, batches: None,
}
_hooks = dict(_DEFAULTS)

#: Raised by a random operation that has no root seed.
NO_SEED = (
    "{} draws random parameters, the draw scope gives no seed and no SeedPlan "
    "is installed: call spectramr_io.seed(n) (spectramr installs a plan per run)"
)
_seed: int | None = None


def register(**hooks: Callable[..., Any]) -> None:
    """Replace hooks by name (``plan_root``, ``worker_cpus``, ``note_pass``)."""
    unknown = sorted(set(hooks) - set(_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown hooks {unknown}; known: {sorted(_DEFAULTS)}")
    _hooks.update(hooks)


def seed(value: int | None) -> None:
    """Seed every random operation of a standalone program (None: unset). A host's ``plan_root``
    takes precedence."""
    global _seed
    _seed = None if value is None else int(value)


def user_seed() -> int | None:
    return _seed


def plan_root() -> int | None:
    root = _hooks["plan_root"]()
    return _seed if root is None else root


def worker_cpus() -> Sequence[int]:
    return _hooks["worker_cpus"]()


def note_pass(dataset: Any, batches: Sequence[Sequence[int]]) -> None:
    _hooks["note_pass"](dataset, batches)
