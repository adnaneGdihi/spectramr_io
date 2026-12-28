"""What a scanner adjusts before a scan: shims, flip angle and receiver gain, each with its own error.
SIMULATED.

``prescan(scanner, maps, matrix, Prescan(...))`` returns the scanner as it is after the adjustment and a
record of what was set. The shim is the least-squares fit of the harmonics of
``scanner_fields.HARMONICS`` to a measured field map over the object, taken off the true field.
The flip angle is calibrated on the mean of the transmit field over the object, as a reference
voltage is. Steps that are not asked for leave their value as it is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io import _native
from spectramr_io.scanner_fields import HARMONICS, b0_harmonics, positions

__all__ = ["SHIM_TERMS", "Prescan", "prescan", "shim"]

#: The harmonics of each shim order; order 0 is the centre frequency.
SHIM_TERMS = {0: ("1",), 1: ("x", "y", "z"), 2: ("xy", "xz", "yz", "x2-y2", "z2")}


@dataclass(frozen=True)
class Prescan:
    """``shim_order`` 0 sets the centre frequency, 1 the gradients as well, 2 also the second-order shims;
    None leaves the field. ``map_error_hz`` is the noise of a cell of the field map it is fitted to and
    ``max_shim_hz`` the most a shim gives at ``radius_mm``. ``calibrate_flip`` sets the mean flip angle over the
    object to the nominal one, off by the relative ``flip_error``; ``gain_error`` is that of the receiver
    gain (``Digitiser.fill``). Errors are standard deviations, drawn from ``seed``."""

    shim_order: int | None = None
    map_error_hz: float = 0.0
    max_shim_hz: float | None = None
    radius_mm: float = 100.0
    calibrate_flip: bool = False
    flip_error: float = 0.0
    gain_error: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.shim_order not in (None, *SHIM_TERMS):
            raise ValueError(
                f"Prescan.shim_order must be one of {sorted(SHIM_TERMS)} or None, got {self.shim_order!r}"
            )
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0):
            raise ValueError(f"Prescan.radius_mm must be positive, got {self.radius_mm!r}")
        if self.max_shim_hz is not None and not self.max_shim_hz >= 0:
            raise ValueError(f"Prescan.max_shim_hz must not be negative, got {self.max_shim_hz!r}")
        errors = {n: getattr(self, n) for n in ("map_error_hz", "flip_error", "gain_error")}
        for name, v in errors.items():
            if not 0 <= v < math.inf:
                raise ValueError(f"Prescan.{name} must be finite and not negative, got {v!r}")
        if any(errors.values()) and self.seed is None:
            raise ValueError("Prescan: an error needs a seed")
        if self.flip_error and not self.calibrate_flip:
            raise ValueError("Prescan.flip_error is that of calibrate_flip, which is off")
        if self.map_error_hz and self.shim_order is None:
            raise ValueError("Prescan.map_error_hz is that of a shim: give shim_order")


def _fit(field: Any, where: Any, mask: Any, names: Sequence[str], radius_mm: float) -> list[float]:
    """The least-squares coefficients of ``names``. In one slice some harmonics are alike; the
    smallest coefficients of those that fit best are taken."""
    import numpy as np
    import torch

    r = where.to(torch.float64) / radius_mm
    on = mask.to(torch.float64)
    columns = torch.stack([(HARMONICS[n](*r) * on).flatten() for n in names])
    # At most 9 x 9 and 9 numbers go to the host, whose solver takes a singular system.
    normal, right = columns @ columns.T, columns @ (field.to(torch.float64) * on).flatten()
    solved = np.linalg.pinv(normal.cpu().numpy(), rcond=1e-10, hermitian=True)
    return (solved @ right.cpu().numpy()).tolist()


def shim(
    b0_hz: Any, where: Any, mask: Any, *, order: int, radius_mm: float = 100.0, map_error_hz: float = 0.0,
    max_shim_hz: float | None = None, seed: int | None = None,
) -> tuple[Any, dict[str, float]]:  # fmt: skip
    """``(b0_hz, coefficients)``: the field (float32, ``where.shape[1:]``) after shims up to ``order`` that
    were fitted to it over ``mask``, and what they add in Hz at ``radius_mm``."""
    import torch

    from spectramr_io import dispatch

    if order not in SHIM_TERMS:
        raise ValueError(f"shim: order must be one of {sorted(SHIM_TERMS)}, got {order!r}")
    if not bool(mask.any()):
        raise ValueError("shim: no cell to shim over")
    names = [n for o in range(order + 1) for n in SHIM_TERMS[o]]
    measured = b0_hz
    if map_error_hz:
        zeros = torch.zeros((1, b0_hz.numel()), dtype=torch.complex64, device=b0_hz.device)
        level = zeros.real.new_full((zeros.shape[1],), float(map_error_hz))
        drawn = dispatch.op("scanner_twin:noise", zeros, level, seed=seed, threads=None)
        measured = b0_hz + drawn.real.view(b0_hz.shape)
    found = dict(zip(names, _fit(measured, where, mask, names, radius_mm), strict=True))
    most = math.inf if max_shim_hz is None else float(max_shim_hz)
    # The centre frequency is the synthesiser's and has no such limit.
    given = {n: -v if n == "1" else -min(max(v, -most), most) for n, v in found.items()}
    return b0_hz + b0_harmonics(where, given, radius_mm=radius_mm), given


def _drawn(spec: Prescan, name: str, size: float) -> float:
    import numpy as np

    if not size:
        return 0.0
    seed = _native.derive_seed(spec.seed, "prescan", [name])
    return float(size * np.random.default_rng(seed).standard_normal())


def prescan(
    scanner: Any, maps: Any, matrix: tuple[int, int], spec: Prescan, *, z_mm: Any = 0.0
) -> tuple[Any, dict[str, Any]]:
    """``(scanner, record)`` after the adjustments of ``spec`` for ``maps``: one slice at ``z_mm``, or a
    sequence of layers with one ``z_mm`` each, as ``play_volume`` takes them. The field of the tissue
    (``maps.b0_hz``) is seen by the shim too."""
    import torch

    from spectramr_io.scanner_volume import _layered

    stack = isinstance(maps, (list, tuple))
    layers = list(maps) if stack else [maps]
    z = [float(v) for v in z_mm] if stack else [float(z_mm)]
    if len(z) != len(layers):
        raise ValueError(f"prescan: {len(layers)} layers need as many z_mm, got {len(z)}")
    pd = torch.stack([m.pd for m in layers])
    cells = (int(pd.shape[1]), int(pd.shape[2]))
    shape, mask = (len(layers), *cells), pd > 0
    record: dict[str, Any] = {"simulated": "SIMULATED"}
    change: dict[str, Any] = {}

    def back(v: Any) -> Any:
        return v.contiguous() if stack else v[0].contiguous()

    if spec.shim_order is not None:
        where = torch.stack(
            [positions(cells, matrix, layers[0].fov_mm, offset_mm=v, device=pd.device) for v in z],
            dim=1,
        )
        own = _layered("b0_hz", scanner.b0_hz, shape, pd.device)
        tissue = [getattr(m, "b0_hz", None) for m in layers]
        carried = torch.stack([torch.zeros_like(own[0]) if t is None else t for t in tissue])
        seed = None if spec.seed is None else _native.derive_seed(spec.seed, "prescan", ["map"])
        total = own + carried
        after, added = shim(
            total, where, mask, order=spec.shim_order, radius_mm=spec.radius_mm,
            map_error_hz=spec.map_error_hz, max_shim_hz=spec.max_shim_hz, seed=seed,
        )  # fmt: skip
        change["b0_hz"] = back(own + (after - total))
        spread = torch.stack([v[mask].double().std(correction=0) for v in (total, after)]).tolist()
        record |= {"shim_hz": added, "radius_mm": spec.radius_mm, "std_hz": spread}
    if spec.calibrate_flip:
        b1 = _layered("b1_scale", scanner.b1_scale, shape, pd.device)
        mean = float(b1[mask].double().mean())
        if not mean > 0:
            raise ValueError("prescan: no transmit field over the object")
        gain = (1.0 + _drawn(spec, "flip", spec.flip_error)) / mean
        change["b1_scale"] = back(b1 * gain)
        record["transmit_gain"] = gain
    if spec.gain_error:
        if scanner.digitiser is None:
            raise ValueError("prescan: gain_error acts on a digitiser, and the scanner has none")
        factor = max(1.0 + _drawn(spec, "gain", spec.gain_error), 0.01)
        change["digitiser"] = replace(scanner.digitiser, fill=scanner.digitiser.fill * factor)
        record["receiver_gain"] = factor
    return replace(scanner, **change), record
