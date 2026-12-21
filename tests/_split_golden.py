"""Record specs of the split-identity golden: JSON-safe descriptions that both the generator
(which runs the Python owners) and the test (which runs the crate) turn into the same objects."""

from __future__ import annotations

from pathlib import PurePosixPath
from types import MappingProxyType, SimpleNamespace
from typing import Any


def build(spec: dict[str, Any]) -> Any:
    """A record from its spec: ``str``, ``path`` (a PathLike), ``dict``, ``map`` (a Mapping that is
    no dict) or ``obj`` (attributes only)."""
    kind = spec["k"]
    if kind == "str":
        return spec["v"]
    if kind == "path":
        return PurePosixPath(spec["v"])
    if kind == "dict":
        return dict(spec["f"])
    if kind == "map":
        return MappingProxyType(dict(spec["f"]))
    if kind == "obj":
        return SimpleNamespace(**spec["f"])
    raise ValueError(f"unknown record kind {kind!r}")


def d(**fields: Any) -> dict[str, Any]:
    return {"k": "dict", "f": fields}


def s(value: str) -> dict[str, Any]:
    return {"k": "str", "v": value}
