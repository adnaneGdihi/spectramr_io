r"""Sodium-23 in the tissue of a patient, for the same sequences and scanner as its protons. SIMULATED.

:func:`acquire_sodium` runs ``scan``, ``play`` or ``play_volume`` on the sodium of ``maps``. Sodium has spin 3/2: in tissue three fifths
of its signal decay with a short T2 and two fifths with a long one (the strengths 3 : 4 : 3 of its transitions). In fluid it has one T2. The two parts
are two pools with one T1 and are scanned one after the other; their signals add.

The signal follows from the concentration without a free factor: over that of water protons it is
``c / 110 000 mM`` times ``nuclei.Nucleus.strength``, about 1 / 570 in CSF at the same bandwidth.

:data:`VALUES` holds what was read, each with its source; relaxation times are used at every field. :data:`EMPTY` tissues have
none that reaches an echo (ASSUMPTION). A tissue that is in neither list is refused by name until ``concentrations`` gives it.

Not modelled: a residual quadrupolar splitting, multiple-quantum signals, two T1 of a pool, sodium inside and outside cells apart,
the chemical shift of a shift reagent. RF exposure must be computed for this nucleus: a pulse needs 3.8 times the field of protons.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io.nuclei import SODIUM
from spectramr_io.tissue_maps import Slab, TissueMaps

__all__ = [
    "EMPTY",
    "FAST_SHARE",
    "VALUES",
    "WATER_PROTONS_MM",
    "Sodium",
    "acquire_sodium",
    "sodium_pools",
]

#: Protons in a litre of water at 37 C: twice 55.1 mol, rounded. Derived from its density.
WATER_PROTONS_MM = 110_000.0
#: Share of the signal that decays with the short T2 where there are two.
FAST_SHARE = 0.6
#: Tissues without sodium that an echo sees. ASSUMPTION: fat holds 17 mM (10.1002/jmri.20322), left out here.
EMPTY = ("background", "gas", "bone", "fat", "marrow")

_REVIEW = "10.1002/jmri.24168"
_BRAIN = "10.1038/s41598-018-22711-0"
_MS = "10.1093/brain/awt149"
_TUMOUR = "10.1148/radiol.2272020483"
_HEART = "10.1148/radiol.2481071027"


@dataclass(frozen=True)
class Sodium:
    """``mm`` is the concentration in the tissue in mmol/l. ``t2_fast_ms`` None: one T2. ``status`` ``derived``: the middle of a
    published range, or a ratio of one paper on the value of another; ``assumption``: some of it was not found."""

    mm: float
    t1_ms: float
    t2_fast_ms: float | None
    t2_ms: float
    status: str
    doi: tuple[str, ...]
    note: str


_GREY = Sodium(
    46.92,
    25.0,
    4.99,
    31.51,
    "source",
    (_BRAIN, _REVIEW),
    "T2* at 7 T; T1 the middle of 15 to 35 ms",
)
_WHITE = Sodium(
    38.15,
    25.0,
    4.44,
    38.25,
    "source",
    (_BRAIN, _REVIEW),
    "T2* at 7 T; T1 the middle of 15 to 35 ms",
)
_FLUID = Sodium(
    145.0,
    52.5,
    None,
    60.0,
    "derived",
    (_REVIEW,),
    "middles of 140 to 150 mM, 50 to 55 and 55 to 65 ms",
)
_LESION = "relaxation of white matter (assumption)"
VALUES: dict[str, Sodium] = {
    "cortical_grey": _GREY,
    "cerebellum_brainstem": replace(_WHITE, status="assumption", note="as white matter"),
    "deep_grey": replace(_GREY, mm=40.30, note="concentration of the thalamus; relaxation of grey matter"),
    "white_matter": _WHITE,
    "csf": _FLUID,
    "ventricle": _FLUID,
    "ms_lesion": replace(_WHITE, mm=51.2, status="assumption", doi=(_MS, _BRAIN),
                         note=f"46.8 over 34.9 mM of normal-appearing white matter; {_LESION}"),
    "tumour_rim": replace(_WHITE, mm=103.0, status="assumption", doi=(_TUMOUR,), note=f"enhancing tumour; {_LESION}"),
    "oedema": replace(_WHITE, mm=98.0, status="assumption", doi=(_TUMOUR,), note=f"FLAIR-bright, around a tumour; {_LESION}"),
    "blood": Sodium(87.0, 30.0, 2.5, 16.0, "derived", ("10.1002/mrm.27996", _REVIEW), "whole blood; middles of ranges"),
    "muscle": Sodium(17.0, 28.2, 3.0, 12.9, "source", ("10.1002/mrm.28428", "10.1186/s12891-022-05879-5"), "calf at 7 T; soleus"),
    "cartilage": Sodium(207.0, 14.5, 0.4, 12.6, "source", ("10.3390/diagnostics11122301",), "patella at 3 T; mean of 200 and 215 mM"),
    "fluid": Sodium(145.0, 37.9, None, 60.0, "assumption", ("10.3390/diagnostics11122301",), "T1 of synovial fluid; the rest of CSF"),
    "myocardium": Sodium(45.0, 28.2, 3.0, 12.9, "assumption", (_HEART,), "relaxation of skeletal muscle"),
    "infarct": Sodium(59.0, 28.2, 3.0, 12.9, "assumption", (_HEART,), "older than 90 days; relaxation of skeletal muscle"),
}  # fmt: skip


def _held(maps: Any, concentrations: Mapping[str, float]) -> dict[str, Sodium]:
    """The sodium of every tissue in ``maps`` that has some."""
    import torch

    names = maps.label_names
    if unknown := sorted(set(concentrations) - set(names)):
        raise ValueError(f"sodium: no tissue {unknown}; the maps know {list(names)}")
    if bad := {k: v for k, v in concentrations.items() if not (math.isfinite(v) and v >= 0)}:
        raise ValueError(f"sodium: a concentration in mmol/l is not negative, got {bad}")
    out, lost = {}, []
    for i in torch.unique(maps.labels[maps.pd > 0]).tolist():
        name = names[i]
        own = VALUES.get(name)
        if name in concentrations:
            base = own or replace(_WHITE, note="relaxation of white matter")
            out[name] = replace(base, mm=float(concentrations[name]), status="given")
        elif own is not None:
            out[name] = own
        elif name not in EMPTY:
            lost.append(name)
    if lost:
        raise ValueError(
            f"sodium: no concentration is held for {', '.join(lost)}; give it in mmol/l with concentrations="
        )
    return out


def sodium_pools(
    maps: TissueMaps, *, concentrations: Mapping[str, float] | None = None
) -> tuple[TissueMaps, TissueMaps]:
    """The sodium of one slice with the short and with the long T2, as maps for a scanner of ``SODIUM.scanner``. ``record["sodium"]``
    lists what each tissue holds."""
    import torch

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab):
        raise ValueError("sodium: needs the TissueMaps of one slice; map it over the slices")
    if "nucleus" in maps.record:
        raise ValueError(f"sodium: these are the maps of {maps.record['nucleus']} already")
    if maps.flow is not None:
        raise ValueError("sodium: flowing blood is not served; replace(maps, flow=None)")
    held = _held(maps, concentrations or {})
    rows = torch.zeros((4, len(maps.label_names)), dtype=torch.float64)
    rows[1:] = 1.0
    for name, s in held.items():
        i = maps.label_names.index(name)
        rows[:, i] = torch.tensor([s.mm, s.t1_ms, s.t2_fast_ms or s.t2_ms, s.t2_ms])
    mm, t1, fast, slow = rows.to(maps.pd)[:, maps.labels.long()]
    share = torch.where(maps.pd > 0, mm, 0.0) / WATER_PROTONS_MM
    note = {n: asdict(s) for n, s in held.items()}
    zero = torch.zeros_like(maps.pd)
    clean = replace(
        maps, adc=zero, adc_known=False, r2_prime=None,
        record={**maps.record, "sodium": note, "simulated": "SIMULATED"},
    )  # fmt: skip
    first, second = (
        SODIUM.maps(clean, share * part, t1_ms=t1, t2_ms=t2, ppm=zero)
        for part, t2 in ((FAST_SHARE, fast), (1.0 - FAST_SHARE, slow))
    )
    return first, second


def acquire_sodium(
    run: Callable[..., Any], seq: Any, maps: Any, scanner: Any, *, noise_seed: int | None,
    concentrations: Mapping[str, float] | None = None, **options: Any,
) -> Any:  # fmt: skip
    """``run(seq, maps, scanner, noise_seed=..., **options)`` of the sodium of ``maps``: ``run`` is ``scan``, ``play``, ``scan_volume`` or
    ``play_volume``, ``maps`` the proton maps it takes (a slice or a sequence of slices), ``scanner`` the scanner as for protons.
    Build ``seq`` with ``SODIUM.limits()``; a gradient echo with a short echo time sees the most."""
    from spectramr_io.scanner_twin import Scan, _convert

    one = isinstance(maps, TissueMaps)
    pools = [sodium_pools(m, concentrations=concentrations) for m in ([maps] if one else maps)]
    fast, slow = zip(*pools, strict=True)
    exact = replace(SODIUM.scanner(scanner), digitiser=None)
    total = run(seq, fast[0] if one else fast, exact, noise_seed=noise_seed, **options)
    rest = run(seq, slow[0] if one else slow, exact, noise_seed=None, **options)
    name = "kspace" if isinstance(total, Scan) else "signal"
    joined = replace(total, **{name: getattr(total, name) + getattr(rest, name)})
    return _convert(joined, scanner)
