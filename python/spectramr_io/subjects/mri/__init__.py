"""MRI stages on a :class:`~spectramr_io.subjects.subject.Subject`: coils, k-space, sampling, volumes.

Each is a :class:`~spectramr_io.subjects.transform.Transform`, usable alone, in a ``Compose`` or in
a loader, on the host or on CUDA. :data:`spectramr_io._stage_names.STAGES` lists them; each is
also ``spectramr_io.<name>``.
"""

from __future__ import annotations

from typing import Any

from spectramr_io._stage_names import STAGES
from spectramr_io.gpu import ensure_quantile_rank_rule

# The native quantile refuses to run until a rule is chosen, and stages here take quantiles.
ensure_quantile_rank_rule()

_MODULE_OF = {name: module for module, names in STAGES.items() for name in names}
__all__ = sorted(_MODULE_OF)


def __getattr__(name: str) -> Any:
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{_MODULE_OF[name]}"), name)
