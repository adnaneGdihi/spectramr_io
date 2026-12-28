r"""A patient that is heated: the temperature of every cell over time, the dose and the tissue it kills. SIMULATED.

:func:`heat` steps the bioheat equation of Pennes,

.. math:: \rho c\,\frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T) - w\,\rho_b c_b\,(T - T_0) + Q ,

on the cells of a slice (nothing crosses it) or of a stack of slices, with the heat ``Q`` of :class:`Spot`, of ``ablation.Needle`` or of anything with
a ``power(where)``. Next to the temperature it keeps the thermal dose in minutes at 43 degrees and the damage integral of Arrhenius; perfusion
stops as tissue dies. The law of Arrhenius kills tissue at rest within hours, so its rate at the core temperature is taken off. :func:`heated` gives the maps at one time: the water shifts by -0.01 ppm per degree and fat does not, T1
grows, the magnetisation falls as one over the absolute temperature, and dead tissue changes T1 and T2.

Values of liver, blood and the damage integral: doi:10.1038/s41598-021-84546-6. Those of other tissue are ASSUMPTIONS. Not modelled: large vessels that carry
heat away, boiling, gas, drying, light and sound themselves (``Q`` is given), and conductivity that depends on temperature.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from typing import Any

from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.patient_field import carry_b0
from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import fat_cells
from spectramr_io.tissue_ops import spacing, stack

__all__ = ["DEAD", "THERMAL", "Heating", "Spot", "Thermal", "heat", "heated"]

_LIVER = "10.1038/s41598-021-84546-6"
#: Density times heat capacity of blood, J/m^3/K.
BLOOD = 1000.0 * 3639.0
#: Arrhenius: 1/s and J/mol, of the same paper; its 4.6 is 99 percent of the cells dead.
RATE, ENERGY, DEAD = 7.39e39, 2.577e5, 4.6
_GAS = 8.314
#: Above this the equation is not that of tissue any more.
BOILING_C = 100.0
#: ppm per degree of water: near independent of the tissue (doi:10.1002/jmri.21265); its size is an ASSUMPTION.
SHIFT_PPM = -0.01
#: Change of T1 per degree: fat measured (doi:10.1002/mrm.24228), water an ASSUMPTION.
T1_FAT, T1_WATER = 0.014, 0.010
#: T1 and T2 of dead tissue over that of living: ASSUMPTIONS.
COAGULATED = {"t1_ms": 0.85, "t2_ms": 0.7}


@dataclass(frozen=True)
class Thermal:
    """``density`` kg/m^3, ``capacity`` J/kg/K, ``conductivity`` W/m/K and ``perfusion`` 1/s, the volume of blood per volume of tissue."""

    density: float
    capacity: float
    conductivity: float
    perfusion: float
    status: str = "assumption"
    doi: str | None = None


_SOFT = Thermal(1050.0, 3600.0, 0.50, 0.005)
#: By tissue; what is not named is :data:`_SOFT`.
THERMAL: dict[str, Thermal] = {
    "liver": Thermal(1080.0, 3455.0, 0.502, 0.019, "source", _LIVER),
    "cortical_grey": Thermal(1045.0, 3700.0, 0.55, 0.012),
    "deep_grey": Thermal(1045.0, 3700.0, 0.55, 0.012),
    "white_matter": Thermal(1040.0, 3600.0, 0.48, 0.004),
    "muscle": Thermal(1090.0, 3420.0, 0.49, 0.0007),
    "fat": Thermal(911.0, 2350.0, 0.21, 0.0005),
    "bone": Thermal(1900.0, 1300.0, 0.32, 0.0003),
    "marrow": Thermal(980.0, 2700.0, 0.28, 0.0005),
    "csf": Thermal(1007.0, 4100.0, 0.57, 0.0),
    "ventricle": Thermal(1007.0, 4100.0, 0.57, 0.0),
    "tumour_core": Thermal(1050.0, 3600.0, 0.50, 0.0),
}


@dataclass(frozen=True)
class Spot:
    """The focus of ultrasound or light: ``peak_w_ml`` at ``centre_mm`` ``(x, y, z)`` of the patient, a Gaussian of ``sigma_mm``
    ``(x, y, z)``, on from ``on_s[0]`` to ``on_s[1]``."""

    centre_mm: tuple[float, float, float]
    sigma_mm: tuple[float, float, float]
    peak_w_ml: float
    on_s: tuple[float, float]

    def __post_init__(self) -> None:
        if not (min(self.sigma_mm) > 0 and self.peak_w_ml >= 0 and 0 <= self.on_s[0] < self.on_s[1]):  # fmt: skip
            raise ValueError(f"tissue_heating: a spot needs a size, a power and a time: {self}")

    def power(self, where: Any) -> Any:
        """W/ml at the points ``(3, ...)`` mm."""
        size = sum(
            ((x - c) / s) ** 2 for x, c, s in zip(where, self.centre_mm, self.sigma_mm, strict=True)
        )
        return self.peak_w_ml * (-0.5 * size).exp()


@dataclass(frozen=True)
class Heating:
    """At each of ``times_s``, float32 on the cells ``(time, [z,] y, x)``: ``temperature_c``, ``cem43`` in minutes and ``damage``, the
    integral whose ``exp(-damage)`` is the share of the cells alive. The truth of a thermometry scan."""

    times_s: tuple[float, ...]
    temperature_c: Any
    cem43: Any
    damage: Any
    record: dict

    def dead(self, time: int = -1) -> Any:
        """Bool cells with 99 percent dead."""
        return self.damage[time] >= DEAD


def _rate(celsius: Any) -> Any:
    """Deaths per second at a temperature, by Arrhenius."""
    return (math.log(RATE) - ENERGY / _GAS / (celsius + 273.15)).exp()


def _places(maps: Any, volume: Any, z_mm: Sequence[float] | None) -> Any:
    """``(3, [z,] y, x)`` mm of the cells."""
    import torch

    layers = list(getattr(maps, "layers", ()) or (maps if isinstance(maps, (tuple, list)) else [maps]))  # fmt: skip
    heights = [m.record.get("slice_z_mm") for m in layers] if z_mm is None else list(z_mm)
    if len(heights) != len(layers) or None in heights:
        raise ValueError("tissue_heating: give z_mm, the height of each slice")
    first, (h, w) = layers[0], layers[0].pd.shape
    matrix = (h // first.oversample, w // first.oversample)
    where = [positions((h, w), matrix, first.fov_mm, offset_mm=float(z), device=first.pd.device) for z in heights]  # fmt: skip
    return torch.stack(where, 1) if volume.pd.ndim == 3 else where[0]


def heat(
    maps: Any, sources: Sequence[Any], times_s: Sequence[float], *, core_c: float = 37.0,
    thermal: Mapping[str, Thermal] | None = None, z_mm: Sequence[float] | None = None, step_s: float | None = None,
) -> Heating:  # fmt: skip
    """The temperature at ``times_s`` (growing, from 0 s) of ``maps``, a slice or equally spaced slices, that start at ``core_c`` and are
    heated by ``sources``. ``thermal`` replaces rows of :data:`THERMAL`. ``step_s`` is by default half of what is stable. The air around the patient takes no
    heat, and neither do the ends of a stack."""
    import torch

    times = [float(t) for t in times_s]
    if not times or times[0] < 0 or any(b <= a for a, b in pairwise(times)):
        raise ValueError(f"tissue_heating: times_s must grow from 0 or later, got {times_s}")
    volume, _ = stack(maps, "tissue_heating")
    if lost := sorted(set(thermal or {}) - set(volume.label_names)):
        raise ValueError(f"tissue_heating: no tissue {lost}")
    table = {**THERMAL, **(thermal or {})}
    rows = [table.get(name, _SOFT) for name in volume.label_names]
    values = torch.tensor([[r.density * r.capacity, r.conductivity, r.perfusion] for r in rows])
    body = volume.labels != volume.label_names.index("background")
    capacity, conductivity, perfusion = values.to(volume.pd)[volume.labels.long()].movedim(-1, 0)
    conductivity = torch.where(body, conductivity, 0.0)
    cell = [s * 1e-3 for s in spacing(volume)]
    faces = []
    for axis, s in enumerate(cell):
        a, b = conductivity.narrow(axis, 0, body.shape[axis] - 1), conductivity.narrow(axis, 1, body.shape[axis] - 1)  # fmt: skip
        faces.append(2 * a * b / torch.where(a + b > 0, a + b, 1.0) / s**2)
    where = _places(maps, volume, z_mm)
    powers = [(s.on_s, torch.where(body, 1e6 * s.power(where).to(volume.pd), 0.0)) for s in sources]
    fastest = max(r.conductivity / (r.density * r.capacity) for r in rows)
    stable = 0.5 / (fastest * sum(1 / s**2 for s in cell))
    limit = 0.5 * stable if step_s is None else float(step_s)
    if not 0 < limit <= stable:
        raise ValueError(f"tissue_heating: step_s must be in (0, {stable:.3g}] here, got {step_s}")
    rise, dose, damage = (torch.zeros_like(volume.pd) for _ in range(3))
    edges = sorted({0.0, *times, *(t for on, _ in powers for t in on if t < times[-1])})
    kept, steps = {}, 0
    highest = torch.zeros((), device=rise.device, dtype=rise.dtype)
    at_rest = _rate(torch.tensor(core_c, dtype=torch.float64)).item()
    if times[0] == 0.0:
        kept[0.0] = (rise.clone(), dose.clone(), damage.clone())
    for start, end in pairwise(edges):
        given = sum((p for on, p in powers if on[0] <= start < on[1]), torch.zeros_like(rise))
        n = math.ceil((end - start) / limit)
        dt = (end - start) / n
        for _ in range(n):
            flow = given - BLOOD * perfusion * torch.exp(-damage) * rise
            for axis, g in enumerate(faces):
                through = g * rise.diff(dim=axis)
                size = through.shape[axis]
                flow.narrow(axis, 0, size).add_(through)
                flow.narrow(axis, 1, size).sub_(through)
            before = rise
            rise = rise + dt * flow / capacity
            highest = torch.maximum(highest, rise.amax())
            middle = core_c + 0.5 * (before + rise)
            dose += dt / 60 * torch.where(middle >= 43, 0.5, 0.25) ** (43 - middle)
            damage += dt * (_rate(middle.double()) - at_rest).clamp_min(0).to(rise)
        steps += n
        if end in times:
            kept[end] = (rise.clone(), dose.clone(), damage.clone())
    # Between two kept times, too: the damage of a boiling moment would stay in them.
    hottest = core_c + float(highest)
    if not hottest < BOILING_C:
        raise ValueError(
            f"tissue_heating: the tissue reaches {hottest:.0f} degrees; it boils at {BOILING_C:g}, which is not modelled. Lower the power"
        )
    grown, doses, damages = (torch.stack([kept[t][i] for t in times]) for i in range(3))
    present = [volume.label_names[i] for i in torch.unique(volume.labels[body]).tolist()]
    record = {
        "simulated": "SIMULATED", "core_c": core_c, "steps": steps, "sources": [repr(s) for s in sources],
        "thermal": {name: asdict(table.get(name, _SOFT)) for name in present},
    }  # fmt: skip
    return Heating(tuple(times), core_c + grown, doses, damages, record)


def heated(maps: Any, heating: Heating, time: int) -> Any:
    """``maps`` as they are at ``heating.times_s[time]``: field, T1, T2 and density of every cell. Give it the maps before the heating."""
    import torch

    volume, restore = stack(maps, "tissue_heating")
    if heating.temperature_c.shape[1:] != volume.pd.shape:
        raise ValueError("tissue_heating: the heating is not on the grid of the maps")
    core = heating.record["core_c"]
    rise = heating.temperature_c[time] - core
    dead = 1 - torch.exp(-heating.damage[time])
    fat = fat_cells(volume)
    t1 = 1 + torch.where(fat, T1_FAT, T1_WATER) * rise
    new = replace(
        volume, pd=volume.pd * (core + 273.15) / (core + 273.15 + rise),
        t1_ms=volume.t1_ms * t1 * torch.where(fat, 1.0, 1 + (COAGULATED["t1_ms"] - 1) * dead),
        t2_ms=volume.t2_ms * torch.where(fat, 1.0, 1 + (COAGULATED["t2_ms"] - 1) * dead),
    )  # fmt: skip
    note = {"time_s": heating.times_s[time], **heating.record}
    out = restore(new, lambda record: {**record, "heating": note})
    shift = torch.where(fat, 0.0, SHIFT_PPM * rise) * GAMMA_MHZ_T * float(volume.field_t)
    layers = maps if isinstance(maps, (tuple, list)) else getattr(maps, "layers", None) or [maps]
    own = [m.b0_hz for m in layers]
    if any(b is not None for b in own):
        carried = torch.stack([torch.zeros_like(m.pd) if b is None else b for m, b in zip(layers, own, strict=True)])  # fmt: skip
        shift = shift + carried.reshape(shift.shape)
    return carry_b0(out, shift)
