"""Edited spectra: GABA by MEGA-PRESS, two scans whose difference holds what is coupled to a pulse at 1.9 ppm. SIMULATED.

:class:`MegaPress` goes where ``Press`` goes and takes one of the two scans; :func:`edited_voxel` takes both and :func:`fit_edited` turns their
difference into mM. The editing pulses are followed by the density matrix (``spin_systems.Edit``), so what they
also touch comes with it: NAA at 2.01 ppm is lost in part, glutamate and glutamine are edited at 3.75 ppm, and with ``macromolecules=True`` the line at
3.00 ppm lies under GABA. GABA is held by the four tissues of the healthy brain (``metabolites.GABA_MM``); lesions and other tissue hold none
unless ``concentrations`` gives it.

Not modelled: frequency drift between the two scans, the displacement of the voxel by the chemical shift, homocarnosine, water that the pulses move.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io import _native
from spectramr_io.metabolites import GABA_MM, Metabolite, tissue_metabolites
from spectramr_io.spectroscopy import Press, Spectra, single_voxel
from spectramr_io.spectroscopy_engine import pools_decay
from spectramr_io.spin_systems import SPINS, Edit, SpinSystem, press_lines

__all__ = ["Edited", "MegaPress", "edited_voxel", "fit_edited"]


@dataclass(frozen=True)
class MegaPress(Press):
    """``Press`` with editing pulses at ``edit_ppm`` (``edited``) or at ``other_ppm``, ``edit_width_hz`` wide at half their turn. The
    echo time of 68 ms is half the period of the coupling of GABA."""

    te2_ms: float = 53.0
    edit_ppm: float = 1.9
    other_ppm: float = 7.5
    edit_width_hz: float = 60.0
    edited: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.te2_ms < self.te1_ms:
            raise ValueError("edited_spectra: te2_ms below te1_ms leaves no room for the pulses")
        if not self.edit_width_hz > 0 or self.edit_ppm == self.other_ppm:
            raise ValueError("edited_spectra: needs edit_width_hz > 0 and two different places")

    def lines(self, system: SpinSystem, f0_mhz: float) -> tuple[Any, Any]:
        at = self.edit_ppm if self.edited else self.other_ppm
        edit = Edit(at, self.edit_width_hz)
        return press_lines(system, f0_mhz, self.te1_ms, self.te2_ms, edit)

    def held(self, tissue: str, concentrations: Any) -> dict[str, Metabolite]:
        given = dict((concentrations or {}).get(tissue, {}))
        if tissue not in GABA_MM or "GABA" in given:
            return tissue_metabolites(tissue, concentrations)
        amount = {**(concentrations or {}), tissue: {**given, "GABA": GABA_MM[tissue]}}
        out = tissue_metabolites(tissue, amount)
        known = {"status": "assumption", "doi": None}
        if tissue != "white_matter":
            known = {"status": "source", "doi": "10.1002/nbm.1754"}
        return {**out, "GABA": replace(out["GABA"], **known)}


@dataclass(frozen=True)
class Edited:
    """The scan with the pulses at the edited place, the one without and their ``difference``, each :class:`Spectra`. The noise of
    the difference is that of two scans."""

    on: Spectra
    off: Spectra
    difference: Spectra


def edited_voxel(
    maps: Any, scanner: Any, sequence: MegaPress, *, centre_mm: tuple[float, float],
    size_mm: tuple[float, float], noise_seed: int | None, concentrations: Mapping | None = None,
) -> Edited:  # fmt: skip
    """Both scans of one voxel (``spectroscopy.single_voxel``), each of ``sequence.averages``."""
    if not isinstance(sequence, MegaPress):
        raise TypeError(f"edited_spectra: needs a MegaPress, got {type(sequence).__name__}")
    pair = []
    for edited in (True, False):
        seed = noise_seed
        if noise_seed is not None:
            seed = _native.derive_seed(int(noise_seed), "edited_spectra", [int(edited)])
        pair.append(
            single_voxel(maps, scanner, replace(sequence, edited=edited), centre_mm=centre_mm,
                         size_mm=size_mm, noise_seed=seed, concentrations=concentrations)
        )  # fmt: skip
    on, off = pair
    note = {**on.record, "edited": {"on_ppm": sequence.edit_ppm, "off_ppm": sequence.other_ppm,
                                    "width_hz": sequence.edit_width_hz}}  # fmt: skip
    difference = replace(
        on, signal=on.signal - off.signal, noise_std=on.noise_std * 2**0.5, record=note
    )
    return Edited(on, off, difference)


def fit_edited(
    scan: Edited, sequence: MegaPress, *, tissue: str = "cortical_grey", coil_weights: Any = None,
    names: tuple[str, ...] = tuple(SPINS),
) -> dict[str, float]:  # fmt: skip
    """mM of ``names`` (all of ``SPINS``) by linear least squares of the difference and of the scan without editing together, with the relaxation of
    ``tissue`` and the linewidth of ``sequence``, plus one amount of all ``macromolecules`` where the sequence has them (as ``"MM"``, over the held one).
    ``coil_weights`` ``(coil,)`` combines the coils; by default the first is taken. A voxel whose field is not
    flat has wider lines than the fit and comes out low."""
    import torch

    from spectramr_io.dispatch import exact_products

    d = scan.difference
    weights = torch.zeros(len(d.signal)).index_fill(0, torch.tensor([0]), 1.0)
    weights = (weights if coil_weights is None else coil_weights).to(d.signal)
    amounts = {tissue: dict.fromkeys(names, 1.0)}
    rows = []
    for edited in (True, False):
        s = replace(sequence, edited=edited)
        pools = s.pools(tissue, d.f0_mhz, amounts)
        damp = torch.exp(-torch.pi * s.linewidth_hz * d.t_s)
        own = [pools_decay([p for p in pools if p.name == n], s, d.t_s) for n in names]
        if s.macromolecules:
            own.append(pools_decay([p for p in pools if p.name.startswith("MM")], s, d.t_s))
        rows.append(torch.stack(own, 1) * damp[:, None])
    on, off = rows
    known = torch.cat([on - off, off]).to(torch.complex128)
    with exact_products(known):
        seen = torch.cat([weights @ d.signal, weights @ scan.off.signal]).to(torch.complex128)
        # The normal equations of real amounts: a few columns, far from dependent.
        a = (known.mH @ known).real
        b = (known.mH @ seen[:, None]).real
    fit = torch.linalg.solve(a, b)[:, 0].tolist()
    return dict(zip([*names, *(["MM"] if sequence.macromolecules else [])], fit, strict=True))
