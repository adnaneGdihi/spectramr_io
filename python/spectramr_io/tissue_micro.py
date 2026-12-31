r"""What a voxel holds beyond its scalar values: diffusion tensors and contrast uptake.

Both are SIMULATED. The fibre directions are a SYNTHETIC smooth field, not anatomy, and every
anisotropy, permeability and relaxivity here is an assumption. Runs on the device of the maps.

Uptake is the extended Tofts model,
:math:`C_t = v_p C_p + K^{trans}\int C_p(\tau)\,e^{-k_{ep}(t-\tau)}d\tau`, :math:`k_{ep} = K^{trans}/v_e`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from itertools import pairwise
from typing import Any

from spectramr_io import body_perfusion
from spectramr_io.late_lesions import column
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import require_values, stack, tissue_mask, with_nuclei

__all__ = [
    "ANISOTROPY",
    "PERMEABILITY",
    "RELAXIVITY",
    "adc_along",
    "diffusion_tensor",
    "plasma_concentration",
    "relaxivity",
    "smooth_direction",
    "tissue_concentration",
    "uptake",
]

#: ``k`` of the eigenvalues ``adc (1 + 2k, 1 - k, 1 - k)``; 0 for a tissue not listed. 0.5 is a
#: fractional anisotropy of 0.71, of the order of dense white matter (Pierpaoli et al. 1996,
#: doi:10.1148/radiology.201.3.8939209). All assumptions.
ANISOTROPY = {
    "white_matter": 0.5,
    "cerebellum_brainstem": 0.2,
    "deep_grey": 0.15,
    "cortical_grey": 0.05,
    "oedema": 0.25,
    "ms_lesion": 0.25,
    "ms_enhancing": 0.25,
    "stroke": 0.3,
    "muscle": 0.25,
    **column("k"),
}

#: ``(K^trans 1/min, v_e, v_p)``. All assumptions.
PERMEABILITY = {
    "tumour_rim": (0.25, 0.3, 0.05),
    "tumour_core": (0.02, 0.4, 0.01),
    "oedema": (0.005, 0.2, 0.02),
    "ms_enhancing": (0.05, 0.2, 0.02),
    "ms_lesion": (0.0, 0.2, 0.02),
    "stroke": (0.0, 0.2, 0.02),
    "white_matter": (0.0, 0.2, 0.02),
    "cortical_grey": (0.0, 0.2, 0.04),
    "deep_grey": (0.0, 0.2, 0.035),
    "cerebellum_brainstem": (0.0, 0.2, 0.035),
    "muscle": (0.01, 0.1, 0.03),
    **body_perfusion.permeability(body_perfusion.LESIONS),
    **column("uptake"),
}

#: ``field T: (r1, r2)`` in 1/(mM s) of gadoterate in plasma at 37 C, of the order of Rohrer et al.
#: 2005 (doi:10.1097/01.rli.0000184756.66360.d3). Status ``assumption``: not re-read.
RELAXIVITY = {0.47: (4.3, 5.5), 1.5: (3.6, 4.3), 3.0: (3.5, 4.9), 4.7: (3.3, 5.0)}

#: Biexponential plasma input ``D sum a_i exp(-m_i t)``: ``a`` in kg/L, ``m`` in 1/min (Tofts and
#: Kermode 1991, doi:10.1002/mrm.1910170208).
_PLASMA = ((3.99, 0.144), (4.78, 0.0111))


def smooth_direction(maps: TissueMaps, seed: int) -> Any:
    """Unit vectors ``(ny, nx, 3)`` of the SYNTHETIC field of :func:`diffusion_tensor`."""
    import torch

    device = maps.pd.device
    ny, nx = maps.pd.shape
    g = torch.Generator().manual_seed(int(seed))
    # Per component: 4 waves of 0.5 to 2 cycles over 240 mm, drawn on the CPU for all devices.
    wave = (torch.rand(3, 4, 4, generator=g, dtype=torch.float32)).to(device)
    y = ((torch.arange(ny, device=device) + 0.5) / ny - 0.5) * maps.fov_mm[0]
    x = ((torch.arange(nx, device=device) + 0.5) / nx - 0.5) * maps.fov_mm[1]
    cycles = 0.5 + 1.5 * wave[..., 0]
    angle = 2 * math.pi * wave[..., 1]
    ky, kx = cycles * angle.sin() / 240.0, cycles * angle.cos() / 240.0
    phase = 2 * math.pi * (ky[..., None, None] * y[:, None] + kx[..., None, None] * x)
    parts = torch.cos(phase + 2 * math.pi * wave[..., 2, None, None]) * (wave[..., 3, None, None])
    direction = parts.sum(1).movedim(0, -1)
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def diffusion_tensor(
    maps: TissueMaps, seed: int, *, anisotropy: Mapping[str, float] | None = None
) -> Any:
    """``(ny, nx, 3, 3)`` mm^2/s in the Pulseq axes ``(x, y, z)``, with a trace of ``3 adc``.

    The principal direction is a SYNTHETIC field that varies smoothly over some centimetres, one
    per ``seed``, the same at any resolution. ``anisotropy`` ``{tissue: 0 to 1}`` goes in the place of
    :data:`ANISOTROPY`.
    """
    import torch

    if not maps.adc_known:
        raise ValueError("diffusion_tensor needs an ADC map, and maps.adc_known is false")
    direction = smooth_direction(maps, seed)
    k = torch.zeros_like(maps.adc)
    for name, value in with_nuclei(ANISOTROPY if anisotropy is None else anisotropy).items():
        k = torch.where(tissue_mask(maps, name), value, k)
    outer = direction[..., :, None] * direction[..., None, :]
    eye = torch.eye(3, device=maps.pd.device)
    return maps.adc[..., None, None] * (
        (1 - k)[..., None, None] * eye + 3 * k[..., None, None] * outer
    )


def adc_along(tensor: Any, b_tensor: Any) -> Any:
    r"""The ADC map an acquisition of ``b_tensor`` ``(3, 3)`` sees: :math:`\mathrm{tr}(BD)/b`,
    ``b = tr B``. Put it in the maps with ``dataclasses.replace(maps, adc=...)``."""
    import torch

    b = torch.as_tensor(b_tensor, dtype=tensor.dtype).to(tensor.device)
    if tensor.shape[-2:] != (3, 3) or b.shape != (3, 3):
        raise ValueError(
            f"adc_along needs (..., 3, 3) and (3, 3), got {tuple(tensor.shape)}, {tuple(b.shape)}"
        )
    trace = b.diagonal().sum()
    if not bool(torch.isfinite(b).all()) or not bool(trace > 0) or not torch.allclose(b, b.T):
        raise ValueError("adc_along: b_tensor must be finite, symmetric and of positive trace")
    return (tensor * b).sum((-2, -1)) / trace


def plasma_concentration(minutes: float, dose: float) -> float:
    """mmol/L in plasma ``minutes`` after a bolus of ``dose`` mmol/kg."""
    return dose * sum(a * math.exp(-m * minutes) for a, m in _PLASMA)


def tissue_concentration(minutes: float, dose: float, ktrans: float, ve: float, vp: float) -> float:
    """mmol/L in tissue of the extended Tofts model, in closed form."""
    out = vp * plasma_concentration(minutes, dose)
    if ktrans == 0:
        return out
    kep = ktrans / ve
    for a, m in _PLASMA:
        gap = kep - m
        # exp(-m t) - exp(-kep t) over kep - m, which tends to t exp(-m t) as the rates meet.
        part = -math.expm1(-gap * minutes) / gap if abs(gap) > 1e-9 else minutes
        out += ktrans * dose * a * math.exp(-m * minutes) * part
    return out


def relaxivity(field_t: float) -> tuple[float, float]:
    """``(r1, r2)`` at ``field_t``: linear in log field between two entries of
    :data:`RELAXIVITY`, held outside them."""
    fields = sorted(RELAXIVITY)
    f = min(max(field_t, fields[0]), fields[-1])
    for low, high in pairwise(fields):
        if f <= high:
            t = math.log(f / low) / math.log(high / low)
            a, b = RELAXIVITY[low], RELAXIVITY[high]
            return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
    return RELAXIVITY[fields[-1]]


def uptake(
    maps: Any, minutes: float, dose: float = 0.1, *,
    permeability: Mapping[str, tuple[float, float, float]] | None = None,
) -> Any:  # fmt: skip
    """``maps`` ``minutes`` after ``dose`` mmol/kg of contrast agent: T1 and T2 shortened by
    ``r C_t`` with the permeability of each tissue's label. A Slab or a sequence of slices comes back
    as such. ``permeability`` goes in the place of :data:`PERMEABILITY`. A tissue without a row is refused
    (``tissue_ops.UNPERFUSED`` takes up nothing); ``(0, 1, 0)`` states that one takes up nothing."""
    import torch

    if not (math.isfinite(minutes) and minutes >= 0 and math.isfinite(dose) and dose >= 0):
        raise ValueError(f"uptake: minutes and dose must not be negative, got {minutes}, {dose}")
    maps, restore = stack(maps, "uptake")
    if maps.record.get("contrast_agent") == "yes" or "uptake" in maps.record:
        raise ValueError("uptake: these maps already hold contrast agent")
    r1, r2 = relaxivity(maps.field_t)
    conc = torch.zeros_like(maps.t1_ms)
    chosen = with_nuclei(PERMEABILITY if permeability is None else permeability)
    require_values(maps, chosen, "uptake: permeability")
    for name, (ktrans, ve, vp) in chosen.items():
        c = tissue_concentration(minutes, dose, ktrans, ve, vp)
        conc = torch.where(tissue_mask(maps, name), c, conc)

    def shortened(t_ms: Any, r: float) -> Any:
        return torch.where(conc > 0, 1 / (1 / t_ms + r * conc * 1e-3), t_ms)

    note = {"minutes": float(minutes), "dose_mmol_kg": float(dose), "r1": r1, "r2": r2,
            "values": "assumption" if permeability is None else "given", "simulated": "SIMULATED"}  # fmt: skip
    out = replace(maps, t1_ms=shortened(maps.t1_ms, r1), t2_ms=shortened(maps.t2_ms, r2))
    return restore(out, lambda record: {**record, "uptake": note})
