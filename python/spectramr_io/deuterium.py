"""Deuterium spectra after labelled glucose: water, glucose, glutamate with glutamine (Glx) and lactate. SIMULATED.

:class:`DeuteriumPulse` goes where ``phosphorus.PulseAcquire`` goes in ``spectroscopy``, so a voxel or an image of spectra comes from the same engine, with
the signal of a spin of one. :func:`fit_deuterium` gives the amounts back.

Read: T1 at 7 T in the brain (doi:10.1002/mrm.70308); the label in glucose, Glx and lactate of normal rat brain and of a glioma, and water in the human brain and liver
(doi:10.1126/sciadv.aat7314); T1 and T2 in the liver at 7 T (doi:10.1007/s10334-025-01320-9). Amounts measured in rats serve people here. ASSUMPTIONS: how many
deuterons a molecule carries, T2 in the brain, how the label builds up over time, the glucose of the liver, the shifts. Only 7 T is served.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from spectramr_io.nuclei import DEUTERIUM, Nucleus
from spectramr_io.phosphorus import PulseAcquire
from spectramr_io.spectroscopy_engine import Pool
from spectramr_io.spectrum_fit import first_coil, pool_columns, real_amounts
from spectramr_io.spin_systems import WATER_PPM
from spectramr_io.tissue_ops import with_nuclei

__all__ = ["FIELD_T", "LINES", "TISSUES", "DeuteriumPulse", "Label", "fit_deuterium"]

FIELD_T = 7.0
_FEYTER, _T1, _BODY = "10.1126/sciadv.aat7314", "10.1002/mrm.70308", "10.1007/s10334-025-01320-9"

#: ``name: (ppm, deuterons per molecule, minutes in which the label builds up)``. HDO is there from the start.
LINES = {"HDO": (4.65, 1, 0.0), "Glc": (3.8, 2, 20.0), "Glx": (2.4, 1, 60.0), "Lac": (1.3, 2, 40.0)}


@dataclass(frozen=True)
class Label:
    """``mm`` of the molecule, 60 minutes after the glucose, with T1 and T2 in ms. ``status`` is that of the amount."""

    mm: float
    t1_ms: float
    t2_ms: float
    status: str = "assumption"
    doi: str | None = None
    relaxation_doi: str | None = _T1


def _brain(**mm: tuple[float, str, str | None]) -> dict[str, Label]:
    times = {"HDO": (450.0, 60.0), "Glc": (66.0, 50.0), "Glx": (149.0, 50.0), "Lac": (297.0, 60.0)}
    return {
        name: Label(amount, *times[name], status, doi) for name, (amount, status, doi) in mm.items()
    }


_NORMAL = _brain(HDO=(10.12, "source", _FEYTER), Glc=(1.5, "source", _FEYTER), Glx=(1.5, "source", _FEYTER), Lac=(0.6, "source", _FEYTER))  # fmt: skip
_TUMOUR = _brain(HDO=(10.12, "assumption", None), Glc=(1.2, "source", _FEYTER), Glx=(0.7, "source", _FEYTER), Lac=(1.3, "source", _FEYTER))  # fmt: skip
_FLUID = _brain(HDO=(12.0, "assumption", None))
TISSUES: dict[str, dict[str, Label]] = with_nuclei({
    **dict.fromkeys(("cortical_grey", "deep_grey", "white_matter", "cerebellum_brainstem"), _NORMAL),
    "tumour_rim": _TUMOUR,
    "tumour_core": _brain(HDO=(10.12, "assumption", None), Lac=(1.3, "assumption", None)),
    "csf": _FLUID,
    "ventricle": _FLUID,
    "liver": {
        "HDO": Label(8.94, 218.0, 28.0, "source", _FEYTER, _BODY),
        "Glc": Label(4.0, 60.0, 31.0, "assumption", None, _BODY),
    },
})  # fmt: skip
#: Tissue whose deuterium is left out: that of fat is natural and small. ASSUMPTION.
_NONE = ("background", "gas", "bone", "fat", "marrow")


@dataclass(frozen=True)
class DeuteriumPulse(PulseAcquire):
    """One pulse of ``flip_deg`` every ``tr_ms``. ``minutes`` since the glucose scales the label, which is that of the table after an hour; at 0 only
    the water of nature is left."""

    tr_ms: float = 300.0
    samples: int = 512
    bandwidth_hz: float = 2000.0
    averages: int = 400
    flip_deg: float = 60.0
    minutes: float = 60.0
    nucleus: Nucleus = field(default=DEUTERIUM, kw_only=True)

    zero_ppm = WATER_PPM

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (math.isfinite(self.minutes) and self.minutes >= 0):
            raise ValueError(f"deuterium: minutes must be at least 0, got {self.minutes}")

    def held(self, tissue: str, concentrations: Mapping | None) -> dict[str, Label]:
        """The label of ``tissue`` at :attr:`minutes`; an amount in ``concentrations`` is taken as it is."""
        given = (concentrations or {}).get(tissue)
        if given is None and tissue not in TISSUES and tissue not in _NONE:
            raise ValueError(
                f"deuterium: nothing is held for {tissue!r}; give {{{tissue!r}: {{name: mM}}}} with concentrations="
            )
        out = {}
        for name, m in TISSUES.get(tissue, {}).items():
            built = LINES[name][2]
            grown = math.expm1(-self.minutes / built) / math.expm1(-60 / built) if built else 1.0
            out[name] = replace(m, mm=m.mm * grown)
        for name, mm in (given or {}).items():
            if name not in LINES:
                raise ValueError(f"deuterium: unknown signal {name!r}; known: {list(LINES)}")
            if not (math.isfinite(mm) and mm >= 0):
                raise ValueError(f"deuterium: {name} in {tissue} must be at least 0 mM, got {mm}")
            base = out.get(name, _NORMAL[name])
            out[name] = replace(base, mm=float(mm), status="given", doi=None)
        return out

    def pools(self, tissue: str, f0_mhz: float, concentrations: Mapping | None) -> list[Pool]:
        held = self.held(tissue, concentrations)
        if held and not math.isclose(f0_mhz, self.nucleus.gamma_mhz_t * FIELD_T, rel_tol=1e-6):
            raise ValueError(f"deuterium: T1 was measured at {FIELD_T} T and holds only there")
        return [
            Pool(name, m.mm, m.t1_ms, m.t2_ms, ([(LINES[name][0] - WATER_PPM) * f0_mhz], [float(LINES[name][1])]))
            for name, m in held.items()
        ]  # fmt: skip

    def note(self, tissue: str, concentrations: Mapping | None) -> dict:
        return {name: asdict(m) for name, m in self.held(tissue, concentrations).items()}


def fit_deuterium(
    spectra: Any, sequence: DeuteriumPulse, *, tissue: str = "cortical_grey", coil_weights: Any = None
) -> dict[str, float]:  # fmt: skip
    """mM of every line of :data:`LINES` in one voxel, with the relaxation of ``tissue``. A voxel of an image is given as
    ``replace(spectra, signal=spectra.image()[:, y, x])``."""
    pools = sequence.pools(tissue, spectra.f0_mhz, {tissue: dict.fromkeys(LINES, 1.0)})
    known = pool_columns(sequence, pools, [n.__eq__ for n in LINES], spectra.t_s)
    fit = real_amounts(known, first_coil(spectra.signal, coil_weights))
    return dict(zip(LINES, fit, strict=True))
