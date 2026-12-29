r"""T1rho contrast: a spin-lock before every excitation, as a closed form. SIMULATED.

The engines play no spin-lock pulse: a pulse of a sequence file is an instant with a flip angle, and nothing relaxes in it. :func:`locked` instead
computes what the preparation leaves of the magnetisation of every cell and runs the scan on it. A pulse of 90 degrees tips the magnetisation
into the plane, a field of ``lock_hz`` along it holds it for ``lock_ms``, and a pulse of -90 degrees brings it back:

.. math:: M_z / M_z^- = e^{-T_{lock} / T_{1\rho}}

on resonance. A field of :math:`\Delta f` off resonance tilts the axis of the lock by :math:`\tan\theta = f_1 / \Delta f`, about which the magnetisation then
turns: with wrong B0 or B1+ the images show bands. ``rotary_echo`` turns the lock round half way, which undoes the error of B1+ and not that of B0.
Along the tilted axis the rate is :math:`\sin^2\theta / T_{1\rho} + \cos^2\theta / T_1`, across it :math:`1 / T_2` (ASSUMPTION).

It is exact for a scan whose every excitation is one of 90 degrees right after its own spin-lock; elsewhere the weight ignores the order of the lines.
Not modelled: relaxation in the two short pulses, T1rho against the direction of collagen, two T1rho in a tissue, a crusher that leaves transverse signal.

:data:`T1RHO` was measured at 3 T at the frequency each entry names. T1rho grows with that frequency, so a lock more than a quarter away from it is refused
until ``t1rho_ms`` gives a value. No tumour, stroke or fluid of a joint is held.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from spectramr_io.fat_pulse import weighted
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.tissue_maps import Slab, TissueMaps, total_ppm
from spectramr_io.tissue_ops import with_nuclei

__all__ = ["KINDS", "T1RHO", "Measured", "SpinLock", "lock_weight", "locked"]

FIELD_T = 3.0
#: How far a lock may be from the frequency of a measurement, as a share of it.
_FAR = 0.25
#: What gives no signal, or fluid that a lock does not see: T1rho is the T2 of the maps (ASSUMPTION).
_AS_T2 = ("background", "gas", "bone", "fat", "marrow", "csf", "ventricle")


class Measured(NamedTuple):
    """T1rho in ms with a lock of ``hz``. ``status`` as in ``tissue_table``."""

    ms: float
    hz: float
    status: str
    doi: str
    note: str


_MENON = "10.1038/s41598-018-19452-5"
T1RHO = with_nuclei({
    "cortical_grey": Measured(72.25, 500.0, "source", _MENON, "grey matter, one exponential"),
    "deep_grey": Measured(72.25, 500.0, "assumption", _MENON, "as cortical grey matter"),
    "white_matter": Measured(67.43, 500.0, "source", _MENON, "one exponential"),
    "cerebellum_brainstem": Measured(67.43, 500.0, "assumption", _MENON, "as white matter"),
    "ms_lesion": Measured(111.82, 300.0, "source", "10.21037/qims-2025-1075", "217 lesions, SD 28 ms"),
    "liver": Measured(43.0, 500.0, "source", "10.1259/bjr/98745548", "healthy; 44.9 in 10.3348/kjr.2017.18.6.898"),
    "muscle": Measured(26.9, 500.0, "source", "10.1038/s41598-017-14581-9", "calf, one exponential"),
    "cartilage": Measured(32.6, 500.0, "source", "10.1002/nbm.3760", "knee, one exponential"),
    "meniscus": Measured(80.0, 575.0, "derived", "10.1186/s12891-017-1560-y", "mean of the deep and superficial zones"),
    "myocardium": Measured(54.0, 750.0, "assumption", "10.1186/s12968-014-0104-y", "remote; the field was not read"),
    "infarct": Measured(79.0, 750.0, "assumption", "10.1186/s12968-014-0104-y", "chronic; the field was not read"),
})  # fmt: skip

#: The signs of the lock along its axis, for equal parts of its time.
KINDS = {"simple": (1.0,), "rotary_echo": (1.0, -1.0)}


@dataclass(frozen=True)
class SpinLock:
    """``lock_ms`` at ``lock_hz``, the nominal amplitude of the field over two pi; ``b1_scale`` of the scanner scales it and both pulses."""

    lock_ms: float
    lock_hz: float = 500.0
    kind: str = "simple"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lock_ms) and self.lock_ms >= 0 and self.lock_hz > 0):
            raise ValueError("SpinLock: lock_ms must be >= 0 and lock_hz positive")
        if self.kind not in KINDS:
            raise ValueError(f"SpinLock: kind must be one of {sorted(KINDS)}, got {self.kind!r}")


def _t1rho(maps: TissueMaps, lock: SpinLock, given: Mapping[str, float]) -> tuple[Any, dict]:
    """T1rho of every cell and the record of where it comes from."""
    import torch

    names = maps.label_names
    if unknown := sorted(set(given) - set(names)):
        raise ValueError(f"t1rho: no tissue {unknown}; the maps know {list(names)}")
    if bad := {k: v for k, v in given.items() if not (math.isfinite(v) and v > 0)}:
        raise ValueError(f"t1rho: a value in ms must be positive, got {bad}")
    out, note, lost = maps.t2_ms.clone(), {}, []
    for i in torch.unique(maps.labels[maps.pd > 0]).tolist():
        name = names[i]
        m = T1RHO.get(name)
        near = m is not None and abs(lock.lock_hz - m.hz) <= _FAR * m.hz and maps.field_t == FIELD_T
        if name in given:
            value, note[name] = given[name], {"ms": given[name], "status": "given"}
        elif near and m is not None:
            value, note[name] = m.ms, m._asdict()
        elif name in _AS_T2:
            note[name] = {"status": "assumption", "note": "the T2 of the maps"}
            continue
        else:
            lost.append(name if m is None else f"{name} ({m.hz:g} Hz at {FIELD_T:g} T)")
            continue
        out = torch.where(maps.labels == i, value, out)
    if lost:
        raise ValueError(
            f"t1rho: nothing was measured at {lock.lock_hz:g} Hz and {maps.field_t:g} T for {', '.join(lost)}; "
            "give the ms with t1rho_ms="
        )
    return out, note


def lock_weight(
    lock: SpinLock, t1rho_ms: Any, t1_ms: Any, t2_ms: Any, offset_hz: Any, b1: Any
) -> Any:
    """What ``lock`` leaves of a unit of longitudinal magnetisation; tensors that broadcast, float64 inside. Below 0 where it comes back inverted."""
    import torch

    r1rho, r1, r2 = (1.0 / x.double() for x in (t1rho_ms, t1_ms, t2_ms))
    f1, off = lock.lock_hz * b1.double(), offset_hz.double()
    full = torch.sqrt(f1**2 + off**2)
    tip = 0.5 * math.pi * b1.double()
    # The frame of the lock: x along the axis of its field, z the static field, y across both.
    mx, my, mz = tip.sin(), torch.zeros_like(full), tip.cos()
    signs = KINDS[lock.kind]
    part = lock.lock_ms / len(signs)
    turn = 2e-3 * math.pi * full * part
    for sign in signs:
        sin, cos = sign * f1 / full, off / full
        rate = sin**2 * r1rho + cos**2 * r1
        rest = cos * r1 / rate
        along = sin * mx + cos * mz
        across = cos * mx - sin * mz
        along = rest + (along - rest) * torch.exp(-rate * part)
        fade = torch.exp(-r2 * part)
        across, my = (
            fade * (across * turn.cos() - my * turn.sin()),
            fade * (across * turn.sin() + my * turn.cos()),
        )
        mx, mz = sin * along + cos * across, cos * along - sin * across
    return mz * tip.cos() + mx * tip.sin()


def locked(
    run: Callable[..., Any], seq: Any, maps: TissueMaps, scanner: Any, lock: SpinLock, *,
    noise_seed: int | None, t1rho_ms: Mapping[str, float] | None = None, **options: Any,
) -> Any:  # fmt: skip
    """``run(seq, maps, scanner, noise_seed=..., **options)``, ``run`` being ``scan`` or ``play``, with ``lock`` before every excitation. ``t1rho_ms``
    ``{tissue: ms}`` goes before :data:`T1RHO`."""
    import torch

    from spectramr_io.scanner_twin import scan

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab):
        raise ValueError("t1rho: needs the TissueMaps of one slice; map it over the slices")
    if maps.flow is not None:
        raise ValueError("t1rho: flowing blood is not served; replace(maps, flow=None)")
    if scanner.errors is not None and scanner.errors.motion is not None:
        raise ValueError(
            "t1rho: the fields of a moving patient are not served; take the motion off"
        )
    values, note = _t1rho(maps, lock, t1rho_ms or {})
    b0, b1 = (torch.as_tensor(v, device=maps.pd.device) for v in (scanner.b0_hz, scanner.b1_scale))
    offset = b0 + total_ppm(maps).double() * GAMMA_MHZ_T * float(maps.field_t)
    alive = maps.pd > 0
    one = torch.ones_like(maps.pd)
    cells = [torch.where(alive, x, one) for x in (values, maps.t1_ms, maps.t2_ms)]
    weight = torch.where(alive, lock_weight(lock, *cells, offset, b1), 0.0).to(maps.pd)
    record = {**maps.record, "t1rho": {"lock": dict(vars(lock)), "tissues": note}}
    return weighted(
        lambda m, on, seed: run(seq, m, on, noise_seed=seed, **options),
        lambda w: replace(maps, pd=maps.pd * w, record=record), weight, scanner, noise_seed,
        "kspace" if getattr(run, "func", run) is scan else "signal",
    )  # fmt: skip
