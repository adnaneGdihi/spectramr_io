"""The chest of a rendered body, or its chest and its abdomen, as layers of a ``thorax``, for the nets of ``aorta_anatomy`` and their flow. SIMULATED."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.body_joints import Warp

__all__ = ["chest_layers", "trunk_layers", "vessels_in_body"]

#: The largest step in z between two points of a vessel that a joint may bend, mm.
_STEP_MM = 12.0


def vessels_in_body(record: Mapping[str, Any], at_mm: float, warp: Any) -> dict[str, list]:
    """``great_vessels`` of the thorax with this ``record`` in the frame of a body whose thorax lies at ``at_mm``; ``warp`` gives the ``Warp`` of the
    thorax at a height of the body. Each radius follows the stretch from right to left and from front to back."""
    out = {}
    for name, course in record["great_vessels"].items():
        p, rows = np.asarray(course, dtype=np.float64), []
        many = np.maximum(np.ceil(abs(np.diff(p[:, 2])) / _STEP_MM), 1).astype(int)
        stretched = [warp(z + at_mm) is not None for z in p[:, 2]]
        # The nets count the points of a pulmonary artery, so only the others get more of them.
        fine = not name.startswith("pulmonary")
        for i, k in enumerate(many):
            k = int(k) if fine and (stretched[i] or stretched[i + 1]) else 1
            rows += [p[i] + (p[i + 1] - p[i]) * j / k for j in range(k)]
        rows.append(p[-1])
        out[name] = [_placed(q, at_mm, warp(q[2] + at_mm)) for q in rows]
    return out


def _placed(q: Any, at_mm: float, warp: Warp | None) -> list[float]:
    x, y, z, r = (float(v) for v in q)
    if warp is not None:
        near = [
            warp.to_body(x + dx, y + dy)
            for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
        ]
        r *= abs((near[1][0] - near[0][0]) * (near[3][1] - near[2][1]) / 4) ** 0.5
        x, y = warp.to_body(x, y)
    return [x, y, z + at_mm, r]


def chest_layers(layers: Any) -> tuple[Any, ...]:
    """The layers of an axial stack of ``render_body`` that show the ``thorax``, as layers of that anatomy: ``record`` is that of the thorax with
    ``great_vessels`` where the body has them, and heights count from its reference slice. ``aorta_anatomy``, ``aorta_disease`` and
    ``pulmonary_embolism`` take them. A net ends with these layers; :func:`trunk_layers` go on into the abdomen."""
    return _layers("chest_layers", layers, "fills_mm")


def trunk_layers(layers: Any) -> tuple[Any, ...]:
    """:func:`chest_layers` with those of the abdomen below, down to the pelvis, for a net that goes through the diaphragm:
    ``aorta_anatomy.whole_aorta_net``. The pelvis keeps the iliac vessels that it draws."""
    return _layers("trunk_layers", layers, "trunk_mm")


def _layers(who: str, layers: Any, part: str) -> tuple[Any, ...]:
    layers = list(layers)
    if not layers or layers[0].record.get("anatomy") != "connected_body":
        raise ValueError(f"{who}: needs the layers of connected_body.render_body")
    record = layers[0].record
    if record["plane"] != "axial":
        raise ValueError(f"{who}: needs plane='axial', got {record['plane']!r}")
    if "thorax" not in record["stations"]:
        raise ValueError(
            f"{who}: no thorax in this field of view, which shows {sorted(record['stations'])}; a heart has no great vessels to replace"
        )
    (low, high), at = record["thorax"][part], record["thorax"]["at_mm"]
    (cx, cy, cz), vessels = record["centre_mm"], record["thorax"]["great_vessels"]
    own = dict(record["stations"]["thorax"])
    own["great_vessels"] = {
        n: [[x - cx, y - cy, z - at, r] for x, y, z, r in course] for n, course in vessels.items()
    }
    out = []
    for m in layers:
        z = cz + m.record["volume"]["offset_mm"]
        if low <= z < high:
            out.append(replace(m, record={**own, "volume": {"z_mm": z - at}}))
    return tuple(out)
