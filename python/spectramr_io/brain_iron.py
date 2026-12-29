"""Iron of the deep grey nuclei. SIMULATED.

The twin's deep grey matter is one tissue; :func:`with_iron` names its nuclei, whose iron differs, so that
:func:`tissue_dephasing.with_r2_prime` and :func:`tissue_susceptibility.carry_susceptibility` give each its R2'
and its field. T1, T2 and PD stay. Runs on the device of the maps.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.blood_products import MAGNETIC
from spectramr_io.lesion_carry import cell_positions
from spectramr_io.tissue_ops import fill, stack, tissue_mask

__all__ = ["IRON_MG_KG", "PPM_PER_MG_KG", "with_iron"]

#: Mean iron of 13 brains, mg per kg of wet tissue, and the rise of the susceptibility with it in grey matter
#: (Langkammer et al. 2012, doi:10.1016/j.neuroimage.2012.05.049).
IRON_MG_KG = {"globus_pallidus": 205.0, "putamen": 160.0, "caudate": 105.0, "thalamus": 50.0}
PPM_PER_MG_KG = 0.00089

#: Centres ``|x|, y`` in mm of the nuclei of the analytic brain (``patient/brain.rs``): thalamus, caudate head and
#: lentiform nucleus of a head of 76 by 96 mm half-axes with ventricles of scale 1.
_CENTRES = {"thalamus": (10.5, 9.0), "caudate": (14.0, -17.0), "putamen": (25.0, -4.0)}
#: The lentiform nucleus is pallidum where it lies this much nearer to the midline than its centre, mm. An
#: assumption.
_PALLIDUM_MM = 1.5
#: No nucleus lies further below the reference slice of a head of drawn height, mm; the hippocampi do.
_LOWEST_MM = -13.2


def with_iron(maps: Any, load: float | dict[str, float] = 1.0) -> Any:
    """Rendered brains (one slice, a Slab or a sequence of slices) whose deep grey matter is named by nucleus and
    holds ``load`` times the mean iron of :data:`IRON_MG_KG`, one number or one for each nucleus (1 where it is
    not named). How iron changes with age or disease is left to the caller."""
    import torch

    volume, restore = stack(maps, "with_iron")
    head, scale = (volume.record.get(k) for k in ("head_semi_axes_mm", "ventricle_scale"))
    if head is None or scale is None:
        raise ValueError(
            "with_iron: the nuclei are placed by the record of a rendered brain, which these maps lack"
        )
    given = load if isinstance(load, dict) else dict.fromkeys(IRON_MG_KG, load)
    if unknown := sorted(set(given) - set(IRON_MG_KG)):
        raise ValueError(f"with_iron: unknown nucleus {unknown}; known {sorted(IRON_MG_KG)}")
    if not all(math.isfinite(v) and v >= 0 for v in given.values()):
        raise ValueError(f"with_iron: load must be finite and not negative, got {load}")
    ny, nx = volume.pd.shape[-2:]
    y = cell_positions(ny, volume.fov_mm[0], volume.oversample, volume.pd)[:, None]
    x = cell_positions(nx, volume.fov_mm[1], volume.oversample, volume.pd)[None].abs()
    wide = {"thalamus": head[0] / 76, "caudate": math.sqrt(scale), "putamen": head[0] / 76}
    away = [(x - cx * wide[name]) ** 2 + (y - cy) ** 2 for name, (cx, cy) in _CENTRES.items()]
    nearest = torch.stack(away).argmin(0)
    inner = x < _CENTRES["putamen"][0] * wide["putamen"] - _PALLIDUM_MM
    layers = maps if isinstance(maps, (tuple, list)) else getattr(maps, "layers", None) or (maps,)
    low = _LOWEST_MM * head[2] / 72.1
    held = [m.record.get("slice_z_mm", 0.0) > low for m in layers]
    held = torch.tensor(held, device=volume.pd.device).reshape(-1, 1, 1)
    deep = tissue_mask(volume, "deep_grey") & (held if volume.pd.ndim == 3 else held[0])
    out = volume
    for i, name in enumerate(_CENTRES):
        out = fill(out, deep & (nearest == i), {}, name)
    out = fill(out, deep & (nearest == 2) & inner, {}, "globus_pallidus")
    # Iron above or below the mean moves the measured susceptibility along the measured slope.
    chi = {
        name: MAGNETIC[name].chi + PPM_PER_MG_KG * iron * (given.get(name, 1.0) - 1)
        for name, iron in IRON_MG_KG.items()
    }
    note: dict[str, Any] = {"iron_load": {n: float(given.get(n, 1.0)) for n in IRON_MG_KG}}
    if any(v != 1.0 for v in given.values()):
        note["susceptibility_ppm"] = chi
    return restore(out, lambda r: {**r, **note})
