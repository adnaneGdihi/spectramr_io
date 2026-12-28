r"""The nuclei a scan can be of, and the one place that holds their gyromagnetic ratios. SIMULATED.

The scan engines are written for protons and use the gyromagnetic ratio through one number only, the Larmor frequency
:math:`f_0 = \bar\gamma B_0`: a chemical shift is ``ppm f0``, a concomitant field ``|G|^2 / (2 f0)`` with ``G`` in Hz/m, the noise of
coil and body a function of ``f0``. Another nucleus at ``B0`` therefore plays exactly like protons at the field

.. math:: B_0' = B_0\, \bar\gamma / \bar\gamma_H ,

with a density times :math:`(\gamma / \gamma_H)\, I (I + 1) / (3/4)`: the magnetisation goes with
:math:`\gamma^2 I (I + 1) B_0` and that of the protons at :math:`B_0'` holds one :math:`\gamma / \gamma_H` of it already.
:meth:`Nucleus.scanner` and :meth:`Nucleus.maps` make that change. Protons pass through both as they are.

A sequence file holds its gradients in Hz/m, so its k-space is that of the nucleus it is played for. What changes is the hardware
behind it: :meth:`Nucleus.limits` gives the limits a sequence must keep, 3.8 times lower for sodium.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "CARBON", "DEUTERIUM", "FLUORINE", "GAMMA_CODATA_HZ_T", "GAMMA_HZ_PER_T", "GAMMA_MHZ_T", "NUCLEI", "PHOSPHORUS", "PROTON", "SODIUM", "WATER_PROTONS_MM", "XENON",
    "Nucleus",
]  # fmt: skip

#: Protons, MHz/T, as the scan engines take it (``kernels::GAMMA_MHZ_T`` of the crate).
GAMMA_MHZ_T = 42.577
#: Protons in a Pulseq file, Hz/T: the constant of its reference tools (``pulseq::GAMMA_HZ_PER_T``).
GAMMA_HZ_PER_T = 42.576e6
#: Protons, Hz/T, for fields made from susceptibility.
GAMMA_CODATA_HZ_T = 42.577478518e6
#: Protons in a litre of water at 37 C, mmol: twice 55.1 mol, rounded. Derived from its density.
WATER_PROTONS_MM = 110_000.0


@dataclass(frozen=True)
class Nucleus:
    """``gamma_mhz_t`` is the gyromagnetic ratio over two pi, ``spin`` the quantum number, ``doi`` where the ratio was read."""

    name: str
    gamma_mhz_t: float
    spin: float
    doi: str | None = None

    @property
    def ratio(self) -> float:
        """The gyromagnetic ratio over that of the protons."""
        return self.gamma_mhz_t / GAMMA_MHZ_T

    @property
    def strength(self) -> float:
        """What the density of a unit of nuclei counts for in the engine, over that of a unit of protons."""
        return self.ratio * self.spin * (self.spin + 1) / 0.75

    def field(self, field_t: float) -> float:
        """The field in T at which protons have the frequency that this nucleus has at ``field_t``."""
        return float(field_t) * self.ratio

    def limits(
        self, *, max_grad_mt_m: float = 40.0, max_slew_t_m_s: float = 150.0
    ) -> dict[str, float]:
        """The options of ``sequence_library`` that keep a sequence for this nucleus within gradients of ``max_grad_mt_m`` and
        ``max_slew_t_m_s``."""
        return {
            "max_grad_mt_m": max_grad_mt_m * self.ratio,
            "max_slew_t_m_s": max_slew_t_m_s * self.ratio,
        }

    def scanner(self, scanner: Any) -> Any:
        """``scanner`` as this nucleus sees it. Its ``b0_hz`` and ``b0_spread_hz`` are those of the protons, as a field map
        measures them. ``snr0`` stays that of unit water signal of protons."""
        if self.ratio == 1.0:
            return scanner
        from spectramr_io.fat_pulse import FatPulse

        errors = scanner.errors
        if errors is not None and isinstance(errors.fat_suppression, FatPulse):
            raise ValueError(
                f"{self.name}: a FatPulse is played on protons; take it off the scanner"
            )
        spread = scanner.b0_spread_hz
        return replace(
            scanner, field_t=self.field(scanner.field_t), b0_hz=scanner.b0_hz * self.ratio,
            b0_spread_hz=None if spread is None else spread * self.ratio,
        )  # fmt: skip

    def maps(self, maps: Any, share: Any, **values: Any) -> Any:
        """``maps`` of this nucleus: ``share`` is how many there are over the protons of water, ``values`` the
        ``t1_ms``, ``t2_ms`` and ``ppm`` they have."""
        b0 = maps.b0_hz
        return replace(
            maps, field_t=self.field(maps.field_t), pd=share * self.strength,
            b0_hz=None if b0 is None else b0 * self.ratio, record={**maps.record, "nucleus": self.name}, **values,
        )  # fmt: skip

    def pool(self, maps: Any, share: Any, *, t1_ms: Any, t2_ms: Any, ppm: Any = 0.0) -> Any:
        """:meth:`maps` of one pool that does not diffuse and has no ``r2_prime``; the times and the shift are numbers or tensors."""
        import torch

        values = {
            k: v if isinstance(v, torch.Tensor) else torch.full_like(maps.pd, float(v))
            for k, v in (("t1_ms", t1_ms), ("t2_ms", t2_ms), ("ppm", ppm))
        }
        clean = replace(maps, adc=torch.zeros_like(maps.pd), adc_known=False, r2_prime=None)
        return self.maps(clean, share, **values)

    def polarised_share(self, field_t: float, celsius: float = 37.0) -> float:
        """What 1 mmol/l of it, fully polarised, counts as density in the scan engine at ``field_t``: over the protons of water, whose thermal
        polarisation at the field that stands for this nucleus is ``h f / 2 k T``."""
        thermal = 6.62607015e-34 * GAMMA_MHZ_T * 1e6 * self.field(field_t)
        thermal /= 2 * 1.380649e-23 * (celsius + 273.15)
        return self.ratio / WATER_PROTONS_MM / thermal


PROTON = Nucleus("1H", GAMMA_MHZ_T, 0.5)
#: 70.808493e6 rad/s/T.
SODIUM = Nucleus("23Na", 11.269522, 1.5, "10.1002/jmri.24168")
PHOSPHORUS = Nucleus("31P", 17.235, 0.5, "10.1002/mrm.26005")
CARBON = Nucleus("13C", 10.708, 0.5, "10.1007/s10334-023-01089-9")
#: The sign of its ratio is negative: it turns the other way, which a receiver that follows it does not see.
XENON = Nucleus("129Xe", 11.777, 0.5, "10.1007/s10334-023-01089-9")
FLUORINE = Nucleus("19F", 40.05, 0.5, "10.1007/s10334-025-01254-2")
DEUTERIUM = Nucleus("2H", 6.536, 1.0, "10.1186/s41747-024-00464-y")
NUCLEI = {n.name: n for n in (PROTON, SODIUM, PHOSPHORUS, CARBON, XENON, FLUORINE, DEUTERIUM)}
