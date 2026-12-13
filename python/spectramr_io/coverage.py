"""Which backend runs each tensor op: the op table ``dispatch.op`` reads and the CUDA ratchet.

Ruling 2026-12-11: every op has a CPU path and a CUDA path. ``TENSOR_OPS`` maps an op name
(``family`` for the existing ``reorient``, ``family:op`` for new ones) to the ``_native`` entry of
each backend. ``MISSING_CUDA`` lists the ops that still lack a CUDA path, each with its reason,
and ``CEILING`` caps its size: the list only shrinks, and ``CEILING`` only moves down.
"""

from __future__ import annotations

from collections.abc import Mapping

TENSOR_OPS: dict[str, dict[str, str]] = {
    "reorient": {"cpu": "reorient_cpu", "cuda": "gpu_reorient"},
}

MISSING_CUDA: dict[str, str] = {}

CEILING = 0


def violations(
    ops: Mapping[str, Mapping[str, str]] = TENSOR_OPS,
    missing: Mapping[str, str] = MISSING_CUDA,
    ceiling: int = CEILING,
) -> list[str]:
    """What breaks the ratchet: an op without CUDA and without a row, a row for an op that has
    a CUDA path (or none at all), a row with no reason, or more rows than ``ceiling``."""
    bad = [f"{o}: no CUDA entry and no MISSING_CUDA row" for o, p in ops.items()
           if "cuda" not in p and o not in missing]
    bad += [f"{o}: listed in MISSING_CUDA but has a CUDA path" for o in missing
            if "cuda" in ops.get(o, {})]
    bad += [f"{o}: listed in MISSING_CUDA but not in TENSOR_OPS" for o in missing if o not in ops]
    bad += [f"{o}: MISSING_CUDA row without a reason" for o, why in missing.items() if not why]
    bad += [f"{o}: no cpu entry" for o, p in ops.items() if "cpu" not in p]
    if len(missing) > ceiling:
        bad.append(f"MISSING_CUDA holds {len(missing)} rows, over the ceiling {ceiling}")
    return bad
