r"""Blood that moves within a voxel (IVIM) and blood labelled upstream of it (ASL).

Both are SIMULATED, and every value here is an assumption: none was read in a source for this module
(``published_values`` holds measured ones).

IVIM (Le Bihan et al. 1988, doi:10.1148/radiology.168.2.3393671) is two pools in a voxel,
:math:`S(b)/S(0) = (1-f)\,e^{-bD} + f\,e^{-bD^*}`; the blood takes the tissue's T1 and T2.
Pseudo-continuous ASL is the single-compartment model of Alsop et al. 2015
(doi:10.1002/mrm.25197), with all labelled blood arrived at readout:
:math:`\Delta M / M_0 = 2\alpha\,f\,T_{1b}\,e^{-PLD/T_{1b}}(1 - e^{-\tau/T_{1b}})/\lambda`.
Through-slice inflow and the velocity phase of flowing blood are ``blood_flow``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from spectramr_io import body_perfusion
from spectramr_io.late_lesions import column
from spectramr_io.tissue_maps import Slab, TissueMaps, slab
from spectramr_io.tissue_ops import require_values, stack, tissue_mask, with_nuclei

__all__ = ["CBF", "D_STAR", "PERFUSION", "asl_difference", "asl_pair", "ivim", "ivim_adc"]

#: Perfusion fraction ``f`` of each tissue. Assumptions.
PERFUSION = {
    "cortical_grey": 0.06,
    "deep_grey": 0.05,
    "cerebellum_brainstem": 0.05,
    "white_matter": 0.03,
    "muscle": 0.1,
    "tumour_rim": 0.1,
    "tumour_core": 0.02,
    "oedema": 0.02,
    "stroke": 0.01,
    "ms_lesion": 0.02,
    "ms_enhancing": 0.04,
    **body_perfusion.fractions(body_perfusion.LESIONS),
    **column("fraction"),
}
#: Pseudo-diffusion of the blood pool, mm^2/s. Assumption.
D_STAR = 10e-3
#: Blood flow in ml / 100 g / min. Assumptions.
CBF = {
    "cortical_grey": 60.0,
    "deep_grey": 55.0,
    "cerebellum_brainstem": 45.0,
    "white_matter": 22.0,
    "tumour_rim": 90.0,
    "tumour_core": 10.0,
    "oedema": 15.0,
    "stroke": 12.0,
    "ms_lesion": 18.0,
    "ms_enhancing": 30.0,
    **body_perfusion.blood_flow(body_perfusion.LESIONS),
    **column("flow"),
}
#: T1 of blood, s, by field: the values Alsop et al. recommend, recalled and not re-read.
T1_BLOOD = {1.5: 1.35, 3.0: 1.65}
#: Labelling efficiency and tissue-blood partition coefficient (ml/g) of the same paper, likewise.
ALPHA, PARTITION = 0.85, 0.9


def _per_tissue(
    maps: TissueMaps, table: Mapping[str, float], what: str | None = None, but: tuple[str, ...] = ()
) -> Any:
    """``table`` as a map; with ``what``, the name of the values, a tissue without one is refused unless it is one of ``but``.
    Blood in vessels perfuses nothing."""
    import torch

    rows = with_nuclei(table)
    if what is not None:
        require_values(maps, rows, what, but=("blood", *but))
    out = torch.zeros_like(maps.pd)
    for name, value in rows.items():
        out = torch.where(tissue_mask(maps, name), value, out)
    return out


def _fraction(maps: TissueMaps, fraction: Any) -> Any:
    import torch

    if fraction is None or isinstance(fraction, Mapping):
        fraction = _per_tissue(maps, PERFUSION if fraction is None else fraction, "ivim: fraction")
    out = torch.as_tensor(fraction, dtype=maps.pd.dtype).to(maps.pd.device).expand(maps.pd.shape)
    if not bool(((out >= 0) & (out <= 1)).all()):
        raise ValueError("ivim: the perfusion fraction must lie in [0, 1]")
    return out


def _d_star(d_star: float) -> float:
    if not (math.isfinite(d_star) and d_star > 0):
        raise ValueError(f"ivim: d_star must be positive, got {d_star}")
    return float(d_star)


def ivim(maps: TissueMaps, *, fraction: Any = None, d_star: float = D_STAR) -> TissueMaps:
    """The two pools of one slice as a :class:`Slab`, whose layers ``scan`` adds: exact for every
    b-value of a sequence. Apply it last: the other patient operations refuse the result, and
    ``play`` takes no Slab (see :func:`ivim_adc`). ``fraction`` is a number, a map or
    ``{tissue: fraction}``, else :data:`PERFUSION`; where it is 0 everywhere ``maps`` is returned as it is."""
    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab):
        raise ValueError("ivim: needs the TissueMaps of one slice; map it over the slices")
    if not maps.adc_known:
        raise ValueError("ivim needs an ADC map, and maps.adc_known is false")
    f = _fraction(maps, fraction)
    d_star = _d_star(d_star)
    if not bool((f > 0).any()):
        return maps
    note = {**maps.record, "pools": "ivim", "d_star": d_star, "simulated": "SIMULATED"}
    # A Slab adds the mean of its layers, so each pool carries twice its share.
    tissue = replace(maps, pd=2 * (1 - f) * maps.pd, record=note)
    blood = replace(maps, pd=2 * f * maps.pd, adc=maps.adc.new_full(maps.adc.shape, d_star))
    return slab([tissue, replace(blood, record=note)])


def ivim_adc(maps: Any, b: float, *, fraction: Any = None, d_star: float = D_STAR) -> Any:
    r"""``maps`` whose ADC is the apparent one at ``b`` s/mm^2,
    :math:`-\ln S(b)/S(0) / b`: exact at that b-value only, and usable by ``play``. Cells with no
    perfusion keep their ADC bit for bit."""
    import torch

    if not (math.isfinite(b) and b > 0):
        raise ValueError(f"ivim_adc: b must be positive, got {b}")
    volume, restore = stack(maps, "ivim_adc")
    if not volume.adc_known:
        raise ValueError("ivim_adc needs an ADC map, and maps.adc_known is false")
    f = _fraction(volume, fraction)
    d_star = _d_star(d_star)
    signal = (1 - f) * torch.exp(-b * volume.adc) + f * math.exp(-b * d_star)
    adc = torch.where(f > 0, -torch.log(signal) / b, volume.adc)
    return restore(replace(volume, adc=adc), lambda r: {**r, "ivim_adc_at_b": float(b)})


def asl_difference(cbf: Any, field_t: float, label_s: float, delay_s: float) -> Any:
    """``delta M / M0`` of pCASL for flow ``cbf`` (ml / 100 g / min), a label of ``label_s`` and a
    post-labelling delay of ``delay_s``."""
    if field_t not in T1_BLOOD:
        raise ValueError(f"asl: a blood T1 is held for {sorted(T1_BLOOD)} T, not {field_t}")
    if not (label_s > 0 and delay_s >= 0):
        raise ValueError(f"asl: label_s {label_s} must be positive, delay_s {delay_s} not negative")
    t1b = T1_BLOOD[field_t]
    per_second = cbf / 6000.0  # ml / 100 g / min to 1 / s at 1 ml/g
    decay = math.exp(-delay_s / t1b) * (1 - math.exp(-label_s / t1b))
    return 2 * ALPHA * t1b * decay / PARTITION * per_second


def asl_pair(
    maps: Any, *, label_s: float = 1.8, delay_s: float = 1.8, cbf: Mapping[str, float] | None = None
) -> tuple[Any, Any]:
    """``(control, label)`` maps: the label lacks ``delta M`` in its proton density, so that the
    difference of the two scans is ``delta M`` times the readout's own factor at the tissue's T1
    and T2. That factor is exact for a long TR; labelled blood's own relaxation in the readout is
    not modelled. ``cbf`` ``{tissue: ml / 100 g / min}`` goes in the place of :data:`CBF`."""
    volume, restore = stack(maps, "asl_pair")
    flow = _per_tissue(volume, CBF if cbf is None else cbf, "asl_pair: cbf")
    delta = asl_difference(flow, volume.field_t, label_s, delay_s) * volume.pd
    note = {"label_s": float(label_s), "delay_s": float(delay_s), "values": "assumption" if cbf is None else "given",
            "simulated": "SIMULATED"}  # fmt: skip
    label = restore(
        replace(volume, pd=volume.pd - delta), lambda r: {**r, "asl": {**note, "image": "label"}}
    )
    control = restore(volume, lambda r: {**r, "asl": {**note, "image": "control"}})
    return control, label
