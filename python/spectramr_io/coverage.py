"""Which backend runs each tensor op: the table the CUDA coverage test reads.

Ruling 2026-12-11: every op has a CPU path and a CUDA path. ``TENSOR_OPS`` names the native entry
point of each backend; ``MISSING_CUDA`` lists the ops that still lack a CUDA path and is a
ratchet: it only shrinks (an op added without a CUDA path must be listed here with a reason).
"""

from __future__ import annotations

TENSOR_OPS: dict[str, dict[str, str]] = {
    "reorient": {"cpu": "reorient_cpu", "cuda": "gpu_reorient"},
}

MISSING_CUDA: dict[str, str] = {}
