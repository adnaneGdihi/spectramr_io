"""T1, T2, proton density and diffusion of mouse and rat tissue at 7 to 11.7 T. SIMULATED.

Read: T1 and T2 of rat myocardium (doi:10.1186/s12968-021-00767-8) and T1 of mouse myocardium (doi:10.1002/mrm.25340), all at 9.4 T. Every other number is an ASSUMPTION, and so
is the way to another field, a power of a third: that T1 rises and T2 falls between 4 and 11.7 T in the rat brain was read (doi:10.1002/mrm.20946), by how much was not.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FIELDS_T", "TISSUES", "RodentTissue", "rodent_tissue"]

FIELDS_T = (7.0, 11.75)
_AT_T, _POWER = 9.4, 1 / 3


@dataclass(frozen=True)
class RodentTissue:
    """T1 and T2 in ms, ``pd`` over that of CSF, ``adc`` in mm^2/s and the shift ``ppm``; ``sources`` ``{field: doi}`` names what was read, the rest is assumed."""

    t1_ms: float
    t2_ms: float
    pd: float
    adc: float
    ppm: float = 0.0
    sources: tuple[tuple[str, str], ...] = ()


#: At 9.4 T, of a mouse.
TISSUES: dict[str, RodentTissue] = {
    "background": RodentTissue(1000.0, 1.0, 0.0, 0.0),
    "cortical_grey": RodentTissue(1900.0, 36.0, 0.85, 7e-4),
    "hippocampus": RodentTissue(1900.0, 38.0, 0.86, 7.5e-4),
    "deep_grey": RodentTissue(1750.0, 34.0, 0.83, 7e-4),
    "white_matter": RodentTissue(1550.0, 29.0, 0.75, 6e-4),
    "cerebellum_brainstem": RodentTissue(1650.0, 31.0, 0.8, 7e-4),
    "csf": RodentTissue(3500.0, 120.0, 1.0, 3e-3),
    "bone": RodentTissue(1200.0, 1.0, 0.1, 0.0),
    "muscle": RodentTissue(1900.0, 21.0, 0.8, 1.4e-3),
    "fat": RodentTissue(500.0, 30.0, 0.9, 0.0, -3.4),
    "lung": RodentTissue(1700.0, 5.0, 0.2, 0.0),
    "blood": RodentTissue(2400.0, 25.0, 0.85, 0.0),
    "myocardium": RodentTissue(1710.0, 10.3, 0.8, 1.4e-3, 0.0, (("t1_ms", "10.1002/mrm.25340"),)),
    "liver": RodentTissue(1400.0, 15.0, 0.75, 1e-3),
    "kidney": RodentTissue(1700.0, 28.0, 0.85, 1.8e-3),
}
_RAT = {
    "myocardium": RodentTissue(
        1148.0, 10.3, 0.8, 1.4e-3, 0.0, tuple((k, "10.1186/s12968-021-00767-8") for k in ("t1_ms", "t2_ms"))
    )
}  # fmt: skip


def rodent_tissue(name: str, species: str, field_t: float) -> tuple[RodentTissue, str]:
    """The values of ``name`` at ``field_t`` and their status: ``source`` when T1 was read at that field, else ``assumption``."""
    if not FIELDS_T[0] <= field_t <= FIELDS_T[1]:
        raise ValueError(f"rodent: serves {FIELDS_T[0]} to {FIELDS_T[1]} T, got {field_t}")
    m = _RAT.get(name, TISSUES[name]) if species == "rat" else TISSUES[name]
    if field_t == _AT_T:
        return m, "source" if m.sources else "assumption"
    k = (field_t / _AT_T) ** _POWER
    return RodentTissue(m.t1_ms * k, m.t2_ms / k, m.pd, m.adc, m.ppm), "assumption"
