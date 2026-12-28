"""The broad lines of macromolecules under the metabolites of a proton spectrum. SIMULATED.

``Press(macromolecules=True)`` adds them to every brain tissue. Shifts are those of a consensus paper (doi:10.1002/nbm.4393), as is the size
of the line at 0.94 ppm: 11.1 mmol of methyl groups per kilogram in the occipital cortex. The others follow it by ratios measured
in a rat at 9.4 T (doi:10.1002/mrm.28910), which are taken for people here (derived). T2 is that of the 0.94 ppm line for all; a line is wider than its T2 by
4.73 Hz per tesla, the couplings inside it. T1 is an ASSUMPTION: 690 ms was measured at 17.2 T (doi:10.1002/mrm.25602), and it is shorter at 3 T.

One set serves grey and white matter and lesions, an ASSUMPTION: white matter holds less. The part at 3.00 ppm is coupled to
that at 1.70 ppm, so that an editing pulse for GABA edits it too (``edited_spectra``); the size of the coupling is an ASSUMPTION.
"""

from __future__ import annotations

from typing import NamedTuple

from spectramr_io.metabolites import BRAIN
from spectramr_io.spin_systems import SpinSystem

__all__ = ["LINES", "SPREAD_HZ_PER_T", "T1_MS", "T2_MS", "Broad", "broad_lines", "broad_note"]

T1_MS, T2_MS = 300.0, 32.0
SPREAD_HZ_PER_T = 4.73
#: Protons of the methyl groups at 0.94 ppm, mmol per litre.
METHYL_MM = 3 * 11.1
_CONSENSUS, _RATIOS = "10.1002/nbm.4393", "10.1002/mrm.28910"


class Broad(NamedTuple):
    """A line: its spins, and the protons in it over those at 0.94 ppm."""

    system: SpinSystem
    ratio: float


def _alone(ppm: float, ratio: float) -> Broad:
    return Broad(SpinSystem((ppm,)), ratio)


#: The line at 3.00 is a spin coupled to one at 1.70, so its partner carries that much of the line there.
LINES: dict[str, Broad] = {
    "MM0.94": _alone(0.94, 1.0),
    "MM1.22": _alone(1.22, 0.28),
    "MM1.43": _alone(1.43, 0.59),
    "MM1.70": _alone(1.70, 0.21),
    "MM2.05": _alone(2.05, 1.14),
    "MM2.27": _alone(2.27, 0.35),
    "MM3.00": Broad(SpinSystem((3.00, 1.70), ((0, 1, 7.3),)), 0.24),
    "MM3.21": _alone(3.21, 0.30),
    "MM3.90": _alone(3.90, 0.68),
    "MM4.20": _alone(4.20, 0.21),
}


def broad_lines(tissue: str) -> dict[str, tuple[Broad, float]]:
    """``{name: (line, mM of protons)}`` of ``tissue``: none outside the brain."""
    if tissue not in BRAIN:
        return {}
    return {name: (line, METHYL_MM * line.ratio) for name, line in LINES.items()}


def broad_note(tissue: str) -> dict:
    return {
        name: {
            "mm": mm, "ppm": line.system.ppm[0], "t1_ms": T1_MS, "t2_ms": T2_MS,
            "status": "source" if name == "MM0.94" else "derived", "doi": [_CONSENSUS, _RATIOS],
            "relaxation_status": "T1 assumption, T2 source",
        }
        for name, (line, mm) in broad_lines(tissue).items()
    }  # fmt: skip
