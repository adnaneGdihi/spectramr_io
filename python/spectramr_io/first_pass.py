r"""The first pass of a contrast bolus through the brain, as in dynamic susceptibility contrast (DSC). SIMULATED.

A bolus enters by the arterial input :math:`C_a(t)`, a gamma-variate whose area is the dose over the cardiac output (the
principle of Stewart and Hamilton). A tissue holds

.. math:: C_t(t) = \frac{\rho}{k_H} \, CBF \int_0^t C_a(\tau - T_0) R(t - \tau) d\tau, \qquad MTT = CBV / CBF,

with its residue function :math:`R`. The agent in the vessels raises R2* by ``R2_STAR`` times :math:`C_t` and R2 by a share of
that; both change the maps, so any sequence shows them. With ``leakage`` the agent also crosses a leaky barrier
(``tissue_micro.PERMEABILITY``) and shortens T1 and T2 there. ``docs/patient-twin.md`` holds what rests on what.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io.late_lesions import column
from spectramr_io.tissue_flow import CBF, _per_tissue
from spectramr_io.tissue_maps import Slab, TissueMaps
from spectramr_io.tissue_micro import PERMEABILITY, relaxivity
from spectramr_io.tissue_ops import require_values, stack, tissue_mask, with_nuclei

__all__ = ["ARRIVAL_S", "CBV", "RESIDUES", "Bolus", "FirstPass", "first_pass"]

#: Blood volume in ml / 100 g. Assumptions.
CBV = {
    "cortical_grey": 4.0,
    "deep_grey": 3.7,
    "cerebellum_brainstem": 3.5,
    "white_matter": 2.0,
    "tumour_rim": 9.0,
    "tumour_core": 1.5,
    "oedema": 1.5,
    "stroke": 1.5,
    "ms_lesion": 1.7,
    "ms_enhancing": 2.5,
    **column("volume"),
}
#: Seconds after the artery until the bolus is in a tissue. Assumption.
ARRIVAL_S = {**dict.fromkeys(CBV, 0.0), "stroke": 4.0, "tumour_core": 1.0, "white_matter": 0.5}
#: Gradient-echo relaxivity of agent in the vessels of a tissue, 1/s per mmol per litre of tissue at 3 T
#: (10.1007/s10334-016-0567-y, volunteers, abstract read). In proportion to the field: an assumption.
R2_STAR = 32.0
#: That of a spin echo over it. Assumption.
R2_SHARE = 0.25
#: Haematocrit of large and of small vessels, and the density of brain in g/ml. Assumptions.
HAEMATOCRIT, DENSITY = (0.45, 0.25), 1.04
#: Step of the convolutions, s.
_STEP = 0.02

#: ``R(t)`` of a mean transit time: 1 at t = 0, with an area of ``mtt``.
RESIDUES = {
    "exponential": lambda t, mtt: np.exp(-t / mtt),
    "box": lambda t, mtt: np.clip((mtt - t) / _STEP + 0.5, 0.0, 1.0),
    "triangle": lambda t, mtt: np.clip(1.0 - t / (2 * mtt), 0.0, None),
}


@dataclass(frozen=True)
class Bolus:
    """``dose`` mmol/kg into ``weight_kg`` with a cardiac output of ``output_l_min``, at the arteries of the brain from
    ``start_s`` on: ``C_a = peak (t / (a b))^a exp(a - t / b)`` with ``shape`` a and ``scale_s`` b, so it peaks after ``a b``. All
    defaults are assumptions. Recirculation is left out."""

    dose: float = 0.1
    start_s: float = 10.0
    weight_kg: float = 70.0
    output_l_min: float = 6.0
    shape: float = 3.0
    scale_s: float = 1.5

    def __post_init__(self) -> None:
        for name in ("weight_kg", "output_l_min", "shape", "scale_s"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"Bolus: {name} must be positive, got {v}")
        for name in ("dose", "start_s"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"Bolus: {name} must not be negative, got {v}")

    @property
    def area(self) -> float:
        """mmol s / L of blood."""
        return self.dose * self.weight_kg / (self.output_l_min / 60.0)

    def arterial(self, times_s: Any) -> np.ndarray:
        """mmol per litre of arterial blood at ``times_s``."""
        t = np.maximum(np.asarray(times_s, dtype=np.float64) - self.start_s, 0.0) / self.scale_s
        unit = t**self.shape * np.exp(-t) / math.gamma(self.shape + 1.0)
        return self.area / self.scale_s * unit


@dataclass(frozen=True)
class FirstPass:
    """``series``: the object at each of ``times_s``. ``tissue_mmol_l`` ``{tissue: (time,)}`` is the agent in the vessels per litre of
    tissue and ``leaked_mmol_l`` that beyond them; ``arterial_mmol_l`` the input. The truth on the cells of the maps: ``cbf`` (ml / 100 g /
    min), ``cbv`` (ml / 100 g), ``mtt_s`` and ``arrival_s``, 0 where nothing flows."""

    series: tuple[Any, ...]
    times_s: tuple[float, ...]
    arterial_mmol_l: np.ndarray
    tissue_mmol_l: dict[str, np.ndarray]
    leaked_mmol_l: dict[str, np.ndarray]
    cbf: Any
    cbv: Any
    mtt_s: Any
    arrival_s: Any
    record: dict
    simulated: bool = True


def _table(given: dict[str, float] | None, table: dict[str, float], what: str) -> dict[str, float]:
    out = with_nuclei({**table, **(given or {})})
    if not all(math.isfinite(v) and v >= 0 for v in out.values()):
        raise ValueError(f"first_pass: {what} must not be negative, got {given}")
    return out


def _held(rate: float, times: np.ndarray, fine: np.ndarray, blood: np.ndarray, kernel: Any) -> Any:
    """``rate`` times the convolution of ``blood`` with ``kernel`` on the grid ``fine``, at ``times``."""
    k = kernel(fine)
    # Trapezium rule: blood starts at 0, so only the first sample of the kernel counts half.
    k[0] *= 0.5
    size = 2 * len(fine)
    out = np.fft.irfft(np.fft.rfft(blood, size) * np.fft.rfft(k, size), size)[: len(fine)]
    # The transform leaves rounding before the blood has come.
    out = np.where(np.cumsum(blood) > 0, np.maximum(out, 0.0), 0.0)
    return rate * _STEP * np.interp(times, fine, out)


def _with_r2_prime(maps: Any, table: dict[str, float]) -> Any:
    layers = {"layers": tuple(_with_r2_prime(m, table) for m in maps.layers)} if isinstance(maps, Slab) else {}  # fmt: skip
    return replace(maps, r2_prime=table, **layers)


def first_pass(
    maps: Any, times_s: Any, bolus: Bolus | None = None, *, residue: str = "exponential",
    cbf: dict[str, float] | None = None, cbv: dict[str, float] | None = None,
    arrival_s: dict[str, float] | None = None, leakage: bool = False,
    permeability: dict[str, tuple[float, float, float]] | None = None,
) -> FirstPass:  # fmt: skip
    """``maps`` (one slice, a Slab or a sequence of slices) at each of ``times_s`` while ``bolus`` passes. ``cbf``, ``cbv`` and
    ``arrival_s`` replace rows of ``tissue_flow.CBF``, :data:`CBV` and :data:`ARRIVAL_S`. Before the bolus, and with no dose,
    the object is ``maps``. R2* less R2 goes to ``r2_prime``, on top of what the maps have. Blood in drawn vessels stays as it
    is: take the input from ``arterial_mmol_l``. A tissue without a flow, volume or arrival is refused, and with ``leakage`` one
    without a row of ``tissue_micro.PERMEABILITY``, whose rows ``permeability`` replaces."""
    import torch

    bolus = Bolus() if bolus is None else bolus
    if residue not in RESIDUES:
        raise ValueError(f"first_pass: residue is one of {sorted(RESIDUES)}, got {residue!r}")
    times = np.asarray(times_s, dtype=np.float64)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or times.min() < 0:
        raise ValueError("first_pass: times_s are one or more seconds from 0")
    volume, restore = stack(maps, "first_pass")
    if {"uptake", "first_pass"} & set(volume.record) or volume.record.get(
        "contrast_agent"
    ) == "yes":
        raise ValueError("first_pass: these maps already hold contrast agent")
    flows, volumes = _table(cbf, CBF, "cbf"), _table(cbv, CBV, "cbv")
    late = _table(arrival_s, ARRIVAL_S, "arrival_s")
    present = [
        n for n in volume.label_names
        if flows.get(n, 0) > 0 and volumes.get(n, 0) > 0 and bool(tissue_mask(volume, n).any())
    ]  # fmt: skip
    if unknown := sorted(
        {*(cbf or {}), *(cbv or {}), *(arrival_s or {}), *(permeability or {})}
        - set(volume.label_names)
    ):
        raise ValueError(f"first_pass: {unknown} are no tissues of these maps")
    # Blood in drawn vessels stays as it is.
    for rows, what in ((flows, "cbf"), (volumes, "cbv")):
        require_values(volume, rows, f"first_pass: {what}", but=("blood",))
    still = tuple(n for n in volume.label_names if n not in present)
    require_values(volume, late, "first_pass: arrival_s", but=still)
    leaky: dict[str, tuple[float, float, float]] = {}
    if leakage:
        leaky = with_nuclei({**PERMEABILITY, **(permeability or {})})
        require_values(volume, leaky, "first_pass: permeability", but=still)
    elif permeability is not None:
        raise ValueError("first_pass: permeability needs leakage=True")
    mtt = {n: 60.0 * volumes[n] / flows[n] for n in present}
    fine = np.arange(0.0, float(times.max()) + 2 * _STEP, _STEP)
    # Of blood with the haematocrit of an artery, in vessels with that of capillaries.
    gain = DENSITY * (1.0 - HAEMATOCRIT[1]) / (1.0 - HAEMATOCRIT[0]) / 6000.0
    vessels, leaked = {}, {}
    for n in present:
        blood = bolus.arterial(fine - late.get(n, 0.0))
        shape = RESIDUES[residue]
        vessels[n] = _held(gain * flows[n], times, fine, blood, lambda t, m=mtt[n]: shape(t, m))
        ktrans, ve, _ = leaky.get(n, (0.0, 1.0, 0.0))
        rate = ktrans / 60.0
        plasma = blood / (1.0 - HAEMATOCRIT[0])
        leaked[n] = _held(rate, times, fine, plasma, lambda t, k=rate / ve: np.exp(-k * t))
    field = float(volume.field_t)
    r1, r2 = relaxivity(field)
    star = R2_STAR * field / 3.0
    note = {
        "dose_mmol_kg": bolus.dose, "start_s": bolus.start_s, "residue": residue, "leakage": bool(leakage),
        "r2_star_per_mM_s": star, "r2_share": R2_SHARE, "values": "assumption", "simulated": "SIMULATED",
    }  # fmt: skip
    at = {n: i for i, n in enumerate(volume.label_names)}
    before = volume.r2_prime or {}

    def frame(i: int) -> Any:
        if not any(vessels[n][i] > 0 for n in present):
            return maps
        rise = torch.zeros((2, len(at)), dtype=torch.float64)
        for n in present:
            rise[0, at[n]] = r1 * leaked[n][i] * 1e-3
            rise[1, at[n]] = (R2_SHARE * star * vessels[n][i] + r2 * leaked[n][i]) * 1e-3
        cells = rise.to(volume.pd)[:, volume.labels.long()]
        t1, t2 = (
            torch.where(r > 0, t / (1.0 + t * r), t)
            for t, r in zip((volume.t1_ms, volume.t2_ms), cells, strict=True)
        )
        out = restore(
            replace(volume, t1_ms=t1, t2_ms=t2),
            lambda r: {**r, "first_pass": {**note, "time_s": float(times[i])}},
        )
        table = dict.fromkeys(volume.label_names, 0.0) if volume.r2_prime is None else dict(before)
        for n in present:
            table[n] = table.get(n, 0.0) + float((1.0 - R2_SHARE) * star * vessels[n][i])
        alone = isinstance(out, TissueMaps)
        done = [_with_r2_prime(m, table) for m in ([out] if alone else out)]
        return done[0] if alone else tuple(done)

    series = tuple(frame(i) for i in range(len(times)))
    cbf_map, cbv_map, mtt_map, late_map = (
        _per_tissue(volume, {n: float(t.get(n, 0.0)) for n in present})
        for t in (flows, volumes, mtt, late)
    )
    return FirstPass(
        series=series, times_s=tuple(times.tolist()), arterial_mmol_l=bolus.arterial(times),
        tissue_mmol_l=vessels, leaked_mmol_l=leaked, cbf=cbf_map, cbv=cbv_map, mtt_s=mtt_map,
        arrival_s=late_map, record=note,
    )  # fmt: skip
