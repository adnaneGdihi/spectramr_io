"""What the tissue of a play does beyond relaxation: pools that exchange, compartments that diffuse each in
its own way, labelled blood that arrives, and an object or its blood that moves while the pulses act.
SIMULATED.

``play(..., physics=SpinPhysics(...))`` and ``play_volume`` serve them for any sequence. The options are
the values; ``spin_compartments`` makes pools from tissue maps and ``spin_play`` plays them. With
nothing in it a :class:`SpinPhysics` leaves a play as it is, bit for bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["BoundPool", "CellPools", "FlowHistory", "LabelledBlood", "MotionPath", "SpinPhysics"]

#: The most one pool may give another over what it takes back, relative: exchange keeps the equilibrium.
_BALANCE = 1e-4
#: The largest turn of a :class:`MotionPath` from the pose of the maps, degrees: the cells keep their orientation
#: (``spin_path``).
MAX_TURN_DEG = 10.0


def _finite(name: str, t: Any, shape: tuple[int, ...]) -> Any:
    import torch

    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or tuple(t.shape) != shape:
        got = tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__
        raise ValueError(f"CellPools: {name} must be a real tensor {shape}, got {got}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"CellPools: {name} holds a non-finite value")
    return t


@dataclass(frozen=True)
class BoundPool:
    """The pool ``index`` of a :class:`CellPools` as macromolecular protons: nothing of it is transverse, and a
    pulse saturates it at the rate ``pi w1^2 g`` of its ``lineshape`` (``kernels/saturation``). ``t2_us`` and
    the centre ``ppm`` from water are maps ``(h, w)``."""

    index: int
    t2_us: Any
    ppm: Any
    lineshape: str = "super_lorentzian"


@dataclass(frozen=True)
class CellPools:
    """The magnetisation of every cell as ``P`` pools. ``share`` ``(P, h, w)`` is the equilibrium of a pool per
    unit of ``maps.pd``; ``t1_ms`` and ``t2_ms`` ``(P, h, w)`` its own relaxation, ``shift_ppm`` ``(P,)`` its line
    from that of the cell, and ``rate`` ``(P, P, h, w)`` or None what flows from the first to the second per second,
    ``share_i rate_ij = share_j rate_ji``. ``diffusion`` ``(F, P, 6, h, w)`` mm^2/s, ``xx, yy, zz, xy, xz,
    yz``, or None for the ADC of the maps, and ``families`` ``(F, h, w)`` or None split the cell into ``F`` parts that do not
    exchange, such as fibres of several directions."""

    share: Any
    t1_ms: Any
    t2_ms: Any
    shift_ppm: tuple[float, ...] = ()
    rate: Any = None
    diffusion: Any = None
    families: Any = None
    bound: BoundPool | None = None
    record: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        import torch

        if not isinstance(self.share, torch.Tensor) or self.share.ndim != 3:
            raise ValueError("CellPools: share must be a tensor (pool, y, x)")
        n, *grid = self.share.shape
        for name in ("share", "t1_ms", "t2_ms"):
            t = _finite(name, getattr(self, name), (n, *grid))
            if not bool((t >= 0).all()):
                raise ValueError(f"CellPools: {name} must not be negative")
        there = self.share > 0
        if not bool(((self.t1_ms > 0) & (self.t2_ms > 0))[there].all()):
            raise ValueError("CellPools: a pool that is there needs a positive T1 and T2")
        shift = tuple(float(v) for v in self.shift_ppm) or (0.0,) * n
        if len(shift) != n or not all(map(math.isfinite, shift)):
            raise ValueError(f"CellPools: shift_ppm needs {n} finite numbers, got {shift}")
        object.__setattr__(self, "shift_ppm", shift)
        if self.rate is not None:
            self._check_rate(n, grid)
        count = 1 if self.families is None else len(self.families)
        if self.families is not None:
            f = _finite("families", self.families, (count, *grid))
            if not bool((f >= 0).all()):
                raise ValueError("CellPools: families must not be negative")
        if self.diffusion is not None:
            _finite("diffusion", self.diffusion, (count, n, 6, *grid))
        if (b := self.bound) is not None:
            if not 0 <= b.index < n:
                raise ValueError(f"CellPools: there is no pool {b.index} to be bound")
            for name in ("t2_us", "ppm"):
                _finite(f"bound.{name}", getattr(b, name), tuple(grid))
            if not bool((b.t2_us[self.share[b.index] > 0] > 0).all()):
                raise ValueError("CellPools: the bound pool needs a positive t2_us")

    def _check_rate(self, n: int, grid: list[int]) -> None:
        rate = _finite("rate", self.rate, (n, n, *grid))
        if not bool((rate >= 0).all()) or bool(rate.diagonal().any()):
            raise ValueError("CellPools: rate must not be negative and 0 from a pool to itself")
        flow = self.share[:, None] * rate
        off = (flow - flow.transpose(0, 1)).abs().amax()
        if float(off) > _BALANCE * float(flow.amax()):
            raise ValueError(
                "CellPools: share_i rate_ij must equal share_j rate_ji, or the equilibrium would not last"
            )

    @property
    def grid(self) -> tuple[int, int]:
        return tuple(self.share.shape[1:])


@dataclass(frozen=True)
class LabelledBlood:
    """Arterial blood labelled at ``starts_s`` of the sequence and delivered to the tissue: the source of the
    general kinetic model (``perfusion_kinetics``), played pulse by pulse. ``cbf`` is a map in ml / 100 g / min and
    ``transit_s`` one in s, or numbers. ``labelling`` is a ``perfusion_kinetics.Labelling``, whose ``delays_s`` the
    sequence replaces. ``control=True`` plays the same without a label: the difference of both is the perfusion."""

    starts_s: tuple[float, ...]
    cbf: Any
    transit_s: Any
    labelling: Any
    t1_blood_s: float
    control: bool = False

    def __post_init__(self) -> None:
        from spectramr_io.perfusion_kinetics import Labelling

        starts = tuple(float(v) for v in self.starts_s)
        object.__setattr__(self, "starts_s", starts)
        if not starts or not all(math.isfinite(v) for v in starts):
            raise ValueError(f"LabelledBlood: starts_s needs finite times, got {starts}")
        if not isinstance(self.labelling, Labelling):
            raise TypeError(f"LabelledBlood: labelling must be a Labelling, got {self.labelling!r}")
        if not (math.isfinite(self.t1_blood_s) and self.t1_blood_s > 0):
            raise ValueError(f"LabelledBlood: t1_blood_s must be positive, got {self.t1_blood_s}")


@dataclass(frozen=True)
class MotionPath:
    """The pose of the object at ``times_s`` of the sequence, ``(T,)`` rising: ``translation_mm`` and
    ``rotation_deg`` ``(T, 3)`` as in ``scanner_errors.Motion``, linear between the times and held outside them.
    The object moves on while it is read, and out of the slice: what enters it has seen the pulses of the
    place it comes from."""

    times_s: tuple[float, ...]
    translation_mm: tuple[tuple[float, float, float], ...]
    rotation_deg: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        t = np.asarray(self.times_s, dtype=np.float64)
        parts = [np.asarray(v, dtype=np.float64) for v in (self.translation_mm, self.rotation_deg)]
        if t.ndim != 1 or not len(t) or any(p.shape != (len(t), 3) for p in parts):
            raise ValueError("MotionPath: needs times (T,), translation and rotation (T, 3)")
        if not all(np.isfinite(v).all() for v in (t, *parts)) or (np.diff(t) <= 0).any():
            raise ValueError("MotionPath: the times must rise and every value be finite")
        if np.abs(parts[1]).max() > MAX_TURN_DEG:
            raise ValueError(
                f"MotionPath: a turn of more than {MAX_TURN_DEG:g} degrees within a scan is not modelled; use "
                "ScannerErrors(motion=...)"
            )
        object.__setattr__(self, "times_s", tuple(t.tolist()))
        for name, p in zip(("translation_mm", "rotation_deg"), parts, strict=True):
            object.__setattr__(self, name, tuple(tuple(row) for row in p.tolist()))

    def at(self, times_s: Any) -> tuple[Any, Any]:
        """``(R (n, 3, 3), d (n, 3) mm)`` at ``times_s``."""
        from spectramr_io.scanner_errors import rotations

        now = np.asarray(times_s, dtype=np.float64)
        shift, turn = (
            np.stack([np.interp(now, self.times_s, column) for column in np.asarray(v).T], 1)
            for v in (self.translation_mm, self.rotation_deg)
        )
        return rotations(turn), shift

    def through(self) -> bool:
        """Whether the object leaves the plane of a slice."""
        return self.tilts or bool(np.asarray(self.translation_mm)[:, 2].any())

    @property
    def tilts(self) -> bool:
        """Whether the slice is turned out of its plane."""
        return bool(np.asarray(self.rotation_deg)[:, :2].any())


@dataclass(frozen=True)
class FlowHistory:
    """The blood of ``maps.flow`` followed through every pulse it meets, in place of the factors of
    ``blood_flow``: for spin echoes, trains and balanced sequences, with preparation pulses and slice profiles. The vessel
    goes on beyond the slice along z, and its cells have the blood of their neighbours in the plane. ``bins`` cut a slice
    of ``uniform`` profile along z (a profile has its own), and ``velocities`` a laminar profile. Blood is followed ``reach_ms`` of its way out of the slice; None is
    the longest time from an excitation to the last sample before the next one."""

    bins: int = 15
    velocities: int = 32
    reach_ms: float | None = None

    def __post_init__(self) -> None:
        for name in ("bins", "velocities"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 1024:
                raise ValueError(f"FlowHistory: {name} must be an int in [1, 1024], got {v!r}")
        r = self.reach_ms
        if r is not None and not (math.isfinite(r) and r >= 0):
            raise ValueError(f"FlowHistory: reach_ms must not be negative, got {r!r}")


@dataclass(frozen=True)
class SpinPhysics:
    """The options of a play that ``spin_play`` serves; all of them may be given together unless a refusal
    names the pair. In a volume ``pools`` is a tuple with one entry per layer."""

    pools: CellPools | tuple[CellPools, ...] | None = None
    label: LabelledBlood | None = None
    path: MotionPath | None = None
    flow: FlowHistory | None = None

    def __post_init__(self) -> None:
        pools = self.pools
        if isinstance(pools, list):
            object.__setattr__(self, "pools", pools := tuple(pools))
        each = pools if isinstance(pools, tuple) else () if pools is None else (pools,)
        kinds = (
            (each, CellPools),
            ((self.label,), LabelledBlood),
            ((self.path,), MotionPath),
            ((self.flow,), FlowHistory),
        )
        for values, kind in kinds:
            if wrong := [v for v in values if v is not None and not isinstance(v, kind)]:
                raise TypeError(f"SpinPhysics: expected a {kind.__name__}, got {wrong[0]!r}")

    def active(self) -> bool:
        return any(v is not None for v in (self.pools, self.label, self.path, self.flow))

    @property
    def record(self) -> dict[str, Any]:
        """The plain values of the options that are on."""
        out: dict[str, Any] = {"simulated": "SIMULATED"}
        if self.pools is not None:
            each = self.pools if isinstance(self.pools, tuple) else (self.pools,)
            out["pools"] = [p.record for p in each]
        if (label := self.label) is not None:
            out["label"] = {
                "starts_s": label.starts_s, "kind": label.labelling.kind, "label_s": label.labelling.label_s,
                "efficiency": label.labelling.efficiency, "t1_blood_s": label.t1_blood_s,
                "control": label.control,
            }  # fmt: skip
        if (path := self.path) is not None:
            names = ("times_s", "translation_mm", "rotation_deg")
            out["path"] = {n: getattr(path, n) for n in names}
        if self.flow is not None:
            out["flow"] = {
                "bins": self.flow.bins,
                "velocities": self.flow.velocities,
                "reach_ms": self.flow.reach_ms,
            }
        return out
