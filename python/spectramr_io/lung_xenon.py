r"""Hyperpolarised xenon-129 in the lungs: the gas, the barrier it dissolves in and the red cells that take it up. SIMULATED.

:func:`acquire_xenon` takes two images in one breath-hold: the gas, whose magnetisation every excitation uses up, and the dissolved phase, which the gas fills again
within a repetition. In the second, barrier and red cells lie 19 ppm apart; at an echo time where they are an odd number of quarter turns apart
(:func:`dixon_te_ms`) one image holds both, and :func:`gas_exchange` separates them, with the gas image as the phase of the coils and the field.

Read: shifts of 198 and 217 ppm, 1 to 2 percent dissolved, a ratio of red cells to barrier of 0.43 in a healthy person (doi:10.1002/mrm.25675),
and T2* of 2.2 and 1.9 ms at 1.5 T (doi:10.1002/jmri.24181). ASSUMPTIONS: the dose, its polarisation, T2* of the gas, the refill time. T2* at another field than 1.5 T must be given. Not
modelled: gravity, diffusion of the gas, the heartbeat in the red cells, gas in the image of the dissolved phase, loss of the gas to that image, oxygen.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io.hyperpolarised_carbon import polarised_share
from spectramr_io.image_grid import centred_image
from spectramr_io.lung_regions import LungRegion, lung_mask, scaled_by_regions
from spectramr_io.nuclei import XENON
from spectramr_io.sequence_encoding import cartesian
from spectramr_io.tissue_maps import Slab, TissueMaps

__all__ = [
    "BLOOD_PPM", "XenonGas", "XenonProtocol", "XenonScan", "acquire_xenon", "dixon_te_ms", "gas_exchange",
]  # fmt: skip

#: Red cells from the barrier.
BLOOD_PPM = 217.0 - 198.0
#: Ideal gas at 37 C and one atmosphere, mmol/l.
_GAS_MM = 101325.0 / (8.314 * 310.15)


@dataclass(frozen=True)
class XenonGas:
    """``dose_ml`` of xenon-129 with ``polarisation`` in lungs of ``lung_ml``, air and tissue together. ``dissolved`` is the xenon in barrier and red cells over that
    in the gas, ``blood_ratio`` the red cells over the barrier, ``refill_ms`` the time in which the gas fills both."""

    dose_ml: float = 300.0
    polarisation: float = 0.3
    lung_ml: float = 3500.0
    dissolved: float = 0.015
    blood_ratio: float = 0.43
    refill_ms: float = 20.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError(f"lung_xenon: every value of the gas must be positive: {self}")
        if self.polarisation > 1 or self.dose_ml > self.lung_ml or self.dissolved > 0.2:
            raise ValueError(f"lung_xenon: polarisation, dose or dissolved share too large: {self}")

    def concentration_mm(self) -> float:
        """Xenon of the gas per litre of lung, as the maps hold it: the moles of the dose over ``lung_ml``."""
        return _GAS_MM * self.dose_ml / self.lung_ml


@dataclass(frozen=True)
class XenonProtocol:
    """Both images are of ``matrix`` ``(ny, nx)``. ``te_ms`` None takes :func:`dixon_te_ms` for the dissolved phase and the gas."""

    matrix: tuple[int, int] = (32, 32)
    tr_ms: float = 15.0
    gas_flip_deg: float = 8.0
    dissolved_flip_deg: float = 20.0
    te_ms: float | None = None
    dwell_us: float = 20.0
    pulse_ms: float = 0.6
    t2_star_ms: tuple[float, float, float] | None = None

    def times(self, field_t: float) -> tuple[float, float, float]:
        """T2* of gas, barrier and red cells in ms."""
        if self.t2_star_ms is not None:
            if len(self.t2_star_ms) != 3 or not min(self.t2_star_ms) > 0:
                raise ValueError("lung_xenon: t2_star_ms is (gas, barrier, red cells), positive")
            return self.t2_star_ms
        if not math.isclose(field_t, 1.5):
            raise ValueError(
                f"lung_xenon: T2* was read at 1.5 T, not {field_t:g}; give t2_star_ms=(gas, barrier, red cells)"
            )
        return (18.0, 2.2, 1.9)

    def sequence(self, maps: Any, *, gas: bool) -> Any:
        from spectramr_io.sequence_library import parsed_sequence

        te = dixon_te_ms(maps.field_t) if self.te_ms is None else self.te_ms
        limits: dict[str, Any] = dict(XENON.limits())
        return parsed_sequence(
            "gradient_echo", ideal_spoiling=True, matrix=self.matrix, fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, te_ms=te,
            tr_ms=self.tr_ms, flip_deg=self.gas_flip_deg if gas else self.dissolved_flip_deg, dwell_us=self.dwell_us,
            pulse_ms=self.pulse_ms, dummies=0 if gas else 10, **limits,
        )  # fmt: skip


@dataclass(frozen=True)
class XenonScan:
    """``gas`` and ``dissolved`` k-space complex64 ``(coil, ny, nx)``. The truth on the cells: ``xenon_mm`` of the gas and ``barrier`` and
    ``blood``, the dissolved xenon over a healthy gas."""

    gas: Any
    dissolved: Any
    xenon_mm: Any
    barrier: Any
    blood: Any
    protocol: XenonProtocol
    gas_model: XenonGas
    te_ms: float
    field_t: float
    record: dict
    simulated: bool = True


def dixon_te_ms(field_t: float, earliest_ms: float = 1.6) -> float:
    """The first echo time from ``earliest_ms`` on at which red cells and barrier are an odd number of quarter turns apart, on the raster of 10 us."""
    quarter = 1e3 / (4 * BLOOD_PPM * XENON.gamma_mhz_t * float(field_t))
    n = max(0, math.ceil((earliest_ms / quarter - 1) / 2))
    return round((2 * n + 1) * quarter, 2)


def acquire_xenon(
    maps: TissueMaps, scanner: Any, *, noise_seed: int | None, gas: XenonGas | None = None,
    protocol: XenonProtocol | None = None, regions: Sequence[LungRegion] = (),
) -> XenonScan:  # fmt: skip
    """Both images of one slice with lungs. ``maps`` and ``scanner`` are those of protons; ``maps.slice_mm`` is the thickness that is excited."""
    import torch

    from spectramr_io import _native
    from spectramr_io.scanner_twin import play

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab) or "nucleus" in maps.record:
        raise ValueError("lung_xenon: needs the proton TissueMaps of one slice")
    gas = XenonGas() if gas is None else gas
    p = XenonProtocol() if protocol is None else protocol
    lung = lung_mask(maps, "lung_xenon")
    t2 = p.times(float(maps.field_t))
    factor = {n: scaled_by_regions(maps, regions, n) for n in ("ventilation", "membrane", "blood")}
    xenon = torch.where(lung, gas.concentration_mm() * factor["ventilation"], 0.0)
    barrier = gas.dissolved / (1 + gas.blood_ratio) * factor["membrane"]
    blood = gas.dissolved - gas.dissolved / (1 + gas.blood_ratio)
    # What reaches the red cells passes the barrier; both are fed by the gas of their own place.
    blood = blood * factor["blood"]
    unit = gas.polarisation * polarised_share(XENON, maps.field_t) / XENON.strength
    zero = torch.zeros_like(maps.pd)
    clean = replace(maps, adc=zero, adc_known=False, r2_prime=None, flow=None)
    seen = replace(XENON.scanner(scanner), digitiser=None)

    def image(share: Any, t1_ms: float, t2_ms: float, ppm: float, seq: Any, seed: int | None) -> Any:  # fmt: skip
        body = XENON.maps(clean, share * unit, t1_ms=zero + t1_ms, t2_ms=zero + t2_ms, ppm=zero + ppm)  # fmt: skip
        played = play(seq, body, seen, matrix=p.matrix, noise_seed=seed)
        return cartesian(played.signal, played.k, p.matrix, maps.fov_mm)

    seeds = [None if noise_seed is None else _native.derive_seed(int(noise_seed), "lung_xenon", [i]) for i in range(2)]  # fmt: skip
    first, second = p.sequence(maps, gas=True), p.sequence(maps, gas=False)
    # Magnetisation that does not come back is a T1 without end.
    of_gas = image(xenon, 1e9, t2[0], 0.0, first, seeds[0])
    dissolved = image(xenon * barrier, gas.refill_ms, t2[1], 0.0, second, seeds[1])
    dissolved = dissolved + image(xenon * blood, gas.refill_ms, t2[2], BLOOD_PPM, second, None)
    healthy = gas.concentration_mm()
    record = {
        "simulated": "SIMULATED", "gas": asdict(gas), "protocol": asdict(p), "t2_star_ms": t2,
        "regions": [asdict(r) for r in regions], "patient": maps.record,
    }  # fmt: skip
    return XenonScan(of_gas, dissolved, xenon, xenon * barrier / healthy, xenon * blood / healthy, p, gas,
                     1e3 * first.timeline()[0].te_s, float(maps.field_t), record)  # fmt: skip


def gas_exchange(scan: XenonScan, *, threshold: float = 0.15) -> dict[str, Any]:
    """Maps ``(ny, nx)``: ``ventilation`` (the gas over its 90th percentile in the lungs), ``barrier_to_gas``, ``blood_to_gas`` and ``blood_to_barrier``, NaN where the
    gas is below ``threshold`` of that percentile."""
    import torch

    def image(k: Any) -> Any:
        return centred_image(k)

    gas, dissolved = image(scan.gas), image(scan.dissolved)
    p, model = scan.protocol, scan.gas_model
    power = gas.abs().square().sum(0)
    size = power.sqrt()
    # Half the voxels of a chest are outside: the percentile is taken over those with gas.
    top = size[size > 0.25 * size.max()].quantile(0.9)
    t2 = p.times(scan.field_t)
    a, b = (math.radians(f) for f in (p.gas_flip_deg, p.dissolved_flip_deg))
    centre = math.sin(a) * math.cos(a) ** (p.matrix[0] // 2) * math.exp(-scan.te_ms / t2[0])
    e = math.exp(-p.tr_ms / model.refill_ms)
    steady = math.sin(b) * (1 - e) / (1 - e * math.cos(b))
    ratio = (dissolved * gas.conj()).sum(0) / power * centre / steady
    # The twin's signal turns as exp(-2 pi i f t).
    turn = 2 * math.pi * BLOOD_PPM * XENON.gamma_mhz_t * scan.field_t * scan.te_ms * 1e-3
    red = cmath.exp(-1j * turn) * math.exp(-scan.te_ms / t2[2])
    if abs(red.imag) < 0.3 * abs(red):
        raise ValueError(
            f"lung_xenon: at {scan.te_ms:g} ms red cells and barrier are nearly in line; use dixon_te_ms"
        )
    blood = ratio.imag / red.imag
    barrier = (ratio.real - blood * red.real) * math.exp(scan.te_ms / t2[1])
    lost = size < threshold * top
    out = {"barrier_to_gas": barrier, "blood_to_gas": blood, "blood_to_barrier": blood / barrier}
    return {"ventilation": size / top, **{k: torch.where(lost, torch.nan, v) for k, v in out.items()}}  # fmt: skip
