"""Write the mask goldens the native kernels are tested against (``test_masks.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_masks_golden.py``.

Each case calls the real Python owner with its draws recorded: ``torch.randperm``,
``torch.multinomial``, ``torch.argsort(descending=True)`` and ``torch.sort`` are wrapped to log
their outputs in call order, split into the main draw and the ``_ensure_sample_budget`` top-up,
and the instance hooks log the fractions the geometry consumed (``_apply_center_patch``,
``_target_sampling_fraction``, ``_current_center_fraction``, ``_guaranteed_core_fraction``).
The test replays those draws into the native family and compares the mask bitwise.

``masks_golden.npz``, one case ``i`` per owner call: ``{i}_family`` and ``{i}_params`` (JSON),
``{i}_ranking`` / ``{i}_perm`` / ``{i}_budget`` (int32, empty when unused) and ``{i}_mask``
(uint8 ``(H, W)``). The line, trajectory, SLE and repetition cases are written by
``gen_masks_golden_lines.py``.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.sampling.registry import (
    _ACCELERATOR_REGISTRY,
    _resolve_accelerator_cls,
)

HERE = Path(__file__).parent
SHAPES = [(32, 24), (33, 40), (48, 48)]
STEPS = [2, 9]


class Recorder:
    """The owner's draws, by phase (``main`` or ``budget``) and kind."""

    def __init__(self) -> None:
        self.phase = "main"
        self.draws: dict[str, dict[str, list[np.ndarray]]] = {"main": {}, "budget": {}}
        self.values: dict[str, list[float]] = {}

    def log(self, kind: str, t: torch.Tensor) -> None:
        self.draws[self.phase].setdefault(kind, []).append(
            t.detach().cpu().numpy().astype(np.int64)
        )

    def get(self, kind: str, phase: str = "main", at: int = 0) -> np.ndarray:
        seen = self.draws[phase].get(kind, [])
        return seen[at] if seen else np.zeros(0, np.int64)

    def value(self, name: str) -> float | None:
        v = self.values.get(name)
        return v[-1] if v else None


@contextlib.contextmanager
def recording(acc):
    rec = Recorder()
    saved = {k: getattr(torch, k) for k in ("randperm", "multinomial", "argsort", "sort")}

    def randperm(*a, **k):
        out = saved["randperm"](*a, **k)
        rec.log("randperm", out)
        return out

    def multinomial(*a, **k):
        out = saved["multinomial"](*a, **k)
        rec.log("multinomial", out)
        return out

    def argsort(*a, **k):
        out = saved["argsort"](*a, **k)
        if k.get("descending"):
            rec.log("argsort", out)
        return out

    def sort(*a, **k):
        out = saved["sort"](*a, **k)
        rec.log("sort", out[1])
        return out

    def value_hook(name, fn, arg=None):
        def hook(*a, **k):
            out = fn(*a, **k)
            rec.values.setdefault(name, []).append(float(a[arg] if arg is not None else out))
            return out

        return hook

    def budget_hook(fn):
        def hook(*a, **k):
            rec.phase = "budget"
            try:
                return fn(*a, **k)
            finally:
                rec.phase = "main"

        return hook

    acc._apply_center_patch = value_hook("patch", acc._apply_center_patch, arg=1)
    acc._target_sampling_fraction = value_hook("target", acc._target_sampling_fraction)
    acc._current_center_fraction = value_hook("current", acc._current_center_fraction)
    acc._guaranteed_core_fraction = value_hook("core", acc._guaranteed_core_fraction)
    acc._ensure_sample_budget = budget_hook(acc._ensure_sample_budget)
    for k, fn in {
        "randperm": randperm,
        "multinomial": multinomial,
        "argsort": argsort,
        "sort": sort,
    }.items():
        setattr(torch, k, fn)
    try:
        yield rec
    finally:
        for k, fn in saved.items():
            setattr(torch, k, fn)


def _rows(acc) -> str:
    return getattr(acc, "line_axis", "y") or "y"


def native_case(name: str, acc, rec: Recorder) -> tuple[str, dict, dict]:
    """The native family, parameters and draws that replay the owner's call."""
    f, patch, core = rec.value("target"), rec.value("patch"), rec.value("core")
    budget = rec.get("randperm", "budget")
    if name == "random_cartesian":
        return name, {"core_fraction": core, "fraction": f}, {"ranking": rec.get("argsort")}
    if name in ("linear", "nested"):
        return name, {"core_fraction": patch, "fraction": f}, {"perm": rec.get("randperm", at=-1)}
    if name in ("uniform_cartesian", "equispaced"):
        p = {"line_axis": _rows(acc), "center_fraction": rec.value("current"), "fraction": f}
        return "uniform_cartesian", p, {"perm": rec.get("randperm"), "budget": budget}
    if name == "variable_density_1d":
        p = {
            "line_axis": _rows(acc),
            "center_fraction": acc.center_fraction,
            "current_center_fraction": rec.value("current"),
            "fraction": f,
            "density_power": acc.density_power,
        }
        return name, p, {"ranking": rec.get("multinomial"), "budget": budget}
    if name == "variable_density_2d_gaussian":
        p = {"core_fraction": core, "fraction": f, "sigma_scaling": acc.sigma_scaling}
        return name, p, {"ranking": rec.get("multinomial"), "budget": budget}
    if name in ("variable_density", "fractional_variable_density"):
        p = {"core_fraction": core, "fraction": f, "density_power": acc.density_power}
        return "variable_density", p, {"ranking": rec.get("argsort")}
    if name == "density_nested":
        p = {
            "line_axis": acc.line_axis,
            "core_fraction": acc.core_fraction,
            "fraction": f,
            "density_power": acc.density_power,
        }
        return name, p, {"ranking": rec.get("argsort")}
    if name == "variable_density_cava":
        return (
            name,
            {"center_fraction": patch, "fraction": f},
            {"ranking": rec.get("sort"), "budget": budget},
        )
    if name == "partial_fourier":
        p = {"line_axis": _rows(acc), "pf_fraction": acc.pf_fraction, "center_fraction": patch}
        return name, p, {}
    if name == "low_pass":
        return name, {"fraction": patch}, {}
    if name == "learned_pattern":
        return name, {"fraction": f}, {"perm": rec.get("randperm"), "budget": budget}
    raise ValueError(name)


CASES = [
    ("random_cartesian", {"center_fraction": 0.04}),
    ("random_cartesian", {"center_fraction": 0.08, "max_acceleration": 4.0}),
    ("linear", {"center_fraction": 0.0325}),
    ("nested", {"center_fraction": 0.04}),
    ("uniform_cartesian", {"center_fraction": 0.08, "line_axis": "y"}),
    ("uniform_cartesian", {"center_fraction": 0.1, "line_axis": "x", "min_center_fraction": 0.04}),
    ("equispaced", {"center_fraction": 0.08}),
    ("variable_density_1d", {"center_fraction": 0.08, "line_axis": "y"}),
    ("variable_density_1d", {"center_fraction": 0.06, "line_axis": "x", "density_power": 3.0}),
    ("variable_density_2d_gaussian", {"center_fraction": 0.04}),
    ("variable_density", {"center_fraction": 0.04}),
    ("variable_density", {"center_fraction": 0.02, "density_power": 1.0}),
    ("fractional_variable_density", {"center_fraction": 0.04}),
    ("density_nested", {"center_fraction": 0.04}),
    ("density_nested", {"center_fraction": 0.08, "line_axis": "x"}),
    ("variable_density_cava", {"center_fraction": 0.04}),
    ("partial_fourier", {"center_fraction": 0.04, "pf_fraction": 0.625, "line_axis": "x"}),
    ("partial_fourier", {"center_fraction": 0.03, "pf_fraction": 0.75}),
    ("low_pass", {"center_fraction": 0.05}),
    ("learned_pattern", {}),
]


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    i = 0
    for k, (name, kwargs) in enumerate(CASES):
        cls = _resolve_accelerator_cls(_ACCELERATOR_REGISTRY[name], name)
        for h, w in SHAPES:
            for t in STEPS:
                kw = {"num_timesteps": 10, "max_acceleration": 8.0} | kwargs
                if name != "partial_fourier" and name != "low_pass":
                    kw["seed"] = 100 + k
                acc = cls(**kw)
                with recording(acc) as rec:
                    mask = acc.get_acceleration_mask((h, w), t)[0].numpy().astype(np.uint8)
                if name in ("uniform_cartesian", "equispaced"):
                    # The family inlines this helper's formula rather than calling it.
                    acc._current_center_fraction(t, acc.center_fraction)
                family, params, draws = native_case(name, acc, rec)
                payload[f"{i}_family"] = np.array(family)
                payload[f"{i}_params"] = np.array(json.dumps(params))
                for d in ("ranking", "perm", "budget"):
                    payload[f"{i}_{d}"] = np.asarray(draws.get(d, np.zeros(0)), np.int32)
                payload[f"{i}_mask"] = mask
                i += 1
    np.savez_compressed(HERE / "masks_golden.npz", **payload)
    print(f"wrote {i} accelerator cases")


if __name__ == "__main__":
    main()
