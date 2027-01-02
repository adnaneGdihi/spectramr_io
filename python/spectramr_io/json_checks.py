"""Checks of a JSON document: each returns the value or raises ``ValueError`` naming ``what``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def require_keys(doc: Any, keys: frozenset[str], what: str) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError(f"{what} must be a JSON object, got {type(doc).__name__}")
    missing, unknown = sorted(keys - doc.keys()), sorted(doc.keys() - keys)
    if missing or unknown:
        raise ValueError(f"{what}: missing keys {missing}, unknown keys {unknown}")
    return doc


def nonempty_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def positive(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{what} must be a positive number, got {value!r}")
    return float(value)


def int_at_least(value: Any, floor: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < floor:
        raise ValueError(f"{what} must be an integer >= {floor}, got {value!r}")
    return value


def finite_floats(value: Any, n: int | None, what: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or (n is not None and len(value) != n):
        raise ValueError(f"{what} must be a list of {n if n is not None else 'finite'} numbers")
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{what} contains a non-finite or non-numeric entry {v!r}")
    return [float(v) for v in value]


def read_json(path: Path | str, what: str) -> Any:
    """An absent file is ``FileNotFoundError``; unreadable JSON is ``ValueError`` naming it."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} at {path} is not readable JSON: {exc}") from exc


def write_json(doc: dict[str, Any], path: Path | str) -> Path:
    """``doc`` indented at ``path``, its directories created; a NaN or infinity is refused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
    return path
