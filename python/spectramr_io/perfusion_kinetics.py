r"""Labelled blood that takes time to arrive: the general kinetic model of ASL. SIMULATED.

``tissue_flow.asl_pair`` takes all labelled blood as arrived. Here it reaches a tissue after its transit time
:math:`\Delta t`, in a bolus of :math:`\tau`, and relaxes there with the T1 of the tissue (Buxton et al. 1998,
doi:10.1002/mrm.1910400308; the abstract was read, the equations of the standard model are recalled). With
:math:`1/T_1' = 1/T_1 + f/\lambda` and :math:`t` from the start of the labelling, for pseudo-continuous labels

.. math:: \Delta M = 2\alpha \frac{M_0}{\lambda} f T_1' e^{-\Delta t/T_{1b}} (1 - e^{-(t-\Delta t)/T_1'})

while the bolus arrives, and :math:`e^{-(t-\tau-\Delta t)/T_1'}(1 - e^{-\tau/T_1'})` in place of the bracket after it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.late_lesions import column
from spectramr_io.tissue_flow import ALPHA, CBF, PARTITION, T1_BLOOD, _per_tissue
from spectramr_io.tissue_ops import present, stack, with_nuclei

__all__ = ["LABELS", "TRANSIT", "TRANSIT_STATUS", "AslSeries", "Labelling", "asl_series"]

_ATT = "source: Juttukonda et al. 2021 (10.1016/j.neuroimage.2021.117807), 36 to 90 years"
#: Seconds until labelled blood arrives, by tissue. White matter is the mean of its juxtacortical and periventricular parts.
TRANSIT = {
    "cortical_grey": 1.46,
    "deep_grey": 1.32,
    "white_matter": 1.815,
    "cerebellum_brainstem": 1.4,
    "tumour_rim": 1.5,
    "tumour_core": 1.8,
    "oedema": 1.9,
    "stroke": 2.5,
    "ms_lesion": 1.9,
    "ms_enhancing": 1.8,
    **column("transit"),
}
TRANSIT_STATUS = dict.fromkeys(TRANSIT, "assumption")
TRANSIT_STATUS |= {"cortical_grey": _ATT, "deep_grey": _ATT, "white_matter": f"derived: {_ATT}"}


def _pseudo_continuous(t: float, tau: float, arrive: Any, t1: Any, t1b: float) -> Any:
    """Magnetisation in the tissue over that delivered per second, in s."""
    import torch

    came = (t - arrive).clamp(0.0, tau)
    since = (t - tau - arrive).clamp_min(0.0)
    return t1 * torch.exp(-arrive / t1b) * torch.exp(-since / t1) * -torch.expm1(-came / t1)


def _pulsed(t: float, tau: float, arrive: Any, t1: Any, t1b: float) -> Any:
    import torch

    since = (t - arrive).clamp_min(0.0)
    came = since.clamp_max(tau)
    # exp(-since / t1) - exp(-(since - came) / t1 - came / t1b) over k, from the smaller term: no overflow, no cancellation.
    k = 1.0 / t1b - 1.0 / t1
    near = (k * came).abs() < 1e-6
    grown = torch.where(
        k > 0,
        torch.exp(-since / t1) * -torch.expm1(-(k * came).clamp_min(0.0)),
        torch.exp(-(since - came) / t1 - came / t1b) * torch.expm1((k * came).clamp_max(0.0)),
    )
    held = torch.where(near, came * torch.exp(-since / t1), grown / torch.where(near, 1.0, k))
    return torch.exp(-arrive / t1b) * held


#: ``kind: (response, labelling efficiency)``. The efficiencies are those Alsop et al. 2015 recommend, recalled.
LABELS: dict[str, tuple[Callable[..., Any], float]] = {
    "pseudo_continuous": (_pseudo_continuous, ALPHA),
    "pulsed": (_pulsed, 0.98),
}


@dataclass(frozen=True)
class Labelling:
    """A labelling of ``kind`` (:data:`LABELS`) with a bolus of ``label_s``. ``delays_s`` run from the end of a
    pseudo-continuous label, or from the pulse of a ``pulsed`` one (the inversion time). ``efficiency`` None is that of the kind."""

    delays_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    label_s: float = 1.8
    kind: str = "pseudo_continuous"
    efficiency: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in LABELS:
            raise ValueError(f"Labelling: kind is one of {sorted(LABELS)}, got {self.kind!r}")
        delays = self.delays_s
        delays = tuple(float(v) for v in (delays if isinstance(delays, Sequence) else (delays,)))
        object.__setattr__(self, "delays_s", delays)
        if not delays or not all(math.isfinite(v) and v >= 0 for v in delays):
            raise ValueError(f"Labelling: delays_s must not be negative, got {delays}")
        if not (math.isfinite(self.label_s) and self.label_s > 0):
            raise ValueError(f"Labelling: label_s must be positive, got {self.label_s}")
        if self.efficiency is not None and not 0 < self.efficiency <= 1:
            raise ValueError(f"Labelling: efficiency must lie in (0, 1], got {self.efficiency}")

    def share(self, delay_s: float, cbf: Any, transit_s: Any, t1_s: Any, t1_blood_s: float) -> Any:
        """``delta M / M0`` at ``delay_s`` of cells with flow ``cbf`` in ml / 100 g / min."""
        response, efficiency = LABELS[self.kind]
        alpha = efficiency if self.efficiency is None else self.efficiency
        per_second = cbf / 6000.0
        t1 = 1.0 / (1.0 / t1_s + per_second / PARTITION)
        t = delay_s + (self.label_s if self.kind == "pseudo_continuous" else 0.0)
        return (
            2 * alpha / PARTITION * per_second
            * response(t, self.label_s, transit_s, t1, t1_blood_s)
        )  # fmt: skip


@dataclass(frozen=True)
class AslSeries:
    """``pairs`` ``(control, label)`` of objects, one per delay of ``labelling``, and the truth on the cells of the maps
    (``(h, w)``, or ``(z, h, w)`` for several slices): ``cbf`` in ml / 100 g / min and ``transit_s``."""

    pairs: tuple[tuple[Any, Any], ...]
    labelling: Labelling
    cbf: Any
    transit_s: Any
    record: dict
    simulated: bool = True


def _values(
    volume: Any, given: Any, table: dict[str, float], name: str, but: tuple[str, ...] = ()
) -> Any:
    """``given`` as a map: None is ``table``, a dictionary changes rows of it, a number or map is taken as it is.
    The tissues ``but`` need no row."""
    import torch

    if given is None or isinstance(given, dict):
        rows = {**table, **(given or {})}
        if unknown := sorted(set(given or {}) - set(volume.label_names)):
            raise ValueError(f"asl_series: {name} names {unknown}, which are no tissues")
        out = _per_tissue(volume, rows, f"asl_series: {name}", but)
    else:
        out = torch.as_tensor(given, dtype=volume.pd.dtype).to(volume.pd.device)
        out = out.expand(volume.pd.shape)
    if not bool((torch.isfinite(out) & (out >= 0)).all()):
        raise ValueError(f"asl_series: {name} must not be negative")
    return out


def asl_series(
    maps: Any, labelling: Labelling | None = None, *, cbf: Any = None, transit_s: Any = None
) -> AslSeries:
    """A control and a label object for every delay of ``labelling``. ``maps`` is one slice, a Slab or a sequence of slices.
    ``cbf`` and ``transit_s`` are maps, numbers or ``{tissue: value}`` that replace rows of ``tissue_flow.CBF`` and
    :data:`TRANSIT`. As in ``asl_pair`` the label lacks ``delta M`` in proton density, so the readout acts on it with the T1 and
    T2 of the tissue: exact for a long TR. A tissue without flow needs no transit time, and has 0 s in the truth if none is given."""
    volume, restore = stack(maps, "asl_series")
    labelling = Labelling() if labelling is None else labelling
    if volume.field_t not in T1_BLOOD:
        raise ValueError(f"asl: a blood T1 is held for {sorted(T1_BLOOD)} T, not {volume.field_t}")
    flow = _values(volume, cbf, CBF, "cbf")
    fed = set(present(volume, flow > 0))
    still = tuple(n for n in volume.label_names if n not in fed)
    late = _values(volume, transit_s, TRANSIT, "transit_s", still)
    status = {n: v for n, v in with_nuclei(TRANSIT_STATUS).items() if n in volume.label_names}
    note = {
        "kind": labelling.kind, "label_s": float(labelling.label_s), "cbf": "assumption" if cbf is None else "given",
        "transit_s": status if transit_s is None else "given", "simulated": "SIMULATED",
    }  # fmt: skip
    pairs = []
    for delay in labelling.delays_s:
        share = labelling.share(delay, flow, late, volume.t1_ms * 1e-3, T1_BLOOD[volume.field_t])

        def tagged(r: dict, image: str, delay: float = delay) -> dict:
            return {**r, "asl": {**note, "delay_s": delay, "image": image}}

        control = restore(volume, lambda r: tagged(r, "control"))
        label = restore(replace(volume, pd=volume.pd * (1.0 - share)), lambda r: tagged(r, "label"))
        pairs.append((control, label))
    return AslSeries(tuple(pairs), labelling, flow, late, note)
