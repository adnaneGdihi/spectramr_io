r"""Hyperpolarised carbon-13: pyruvate that arrives, turns into lactate and bicarbonate, and is used up by every excitation. SIMULATED.

Each cell of the maps follows

.. math:: \dot P = u(t) - (1/T_{1P} + k_{PL} + k_{PB})\,P, \quad \dot L = k_{PL} P - L / T_{1L}, \quad \dot B = k_{PB} P - B / T_{1B},

with a gamma-variate delivery ``u``. The magnetisation is not that of thermal equilibrium and does not come back: an excitation of ``flip`` takes the
share :math:`1 - \cos` of it. Every frame is one single-shot image per metabolite, excited alone. :func:`fit_kpl` finds the rate of conversion from the images of pyruvate and
lactate without knowing ``u``.

Rates of a brain and a glioma were read (doi:10.1016/j.neuroimage.2019.01.027, doi:10.1016/j.nicl.2020.102323). ASSUMPTIONS: how much pyruvate a tissue gets,
T1, T2, the bolus and its polarisation. Not modelled: pyruvate that stays in the vessels of a tissue, lactate that is there before and exchanges its label, alanine, signals of other metabolites in an
image, flow.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from spectramr_io.image_grid import centred_image
from spectramr_io.nuclei import CARBON, GAMMA_MHZ_T, WATER_PROTONS_MM, Nucleus
from spectramr_io.tissue_ops import with_nuclei

__all__ = [
    "METABOLITES", "RATES", "Bolus", "CarbonProtocol", "CarbonSeries", "Rates", "acquire_carbon", "fit_kpl", "polarised_share",
]  # fmt: skip

METABOLITES = ("pyruvate", "lactate", "bicarbonate")
_GRIST, _GLIOMA = "10.1016/j.neuroimage.2019.01.027", "10.1016/j.nicl.2020.102323"


@dataclass(frozen=True)
class Rates:
    """``kpl`` and ``kpb`` in 1/s, and ``delivery``, the pyruvate that arrives over that of grey matter. ``status`` is that of the rates."""

    kpl: float
    kpb: float
    delivery: float
    status: str = "assumption"
    doi: str | None = None


_GREY = Rates(0.012, 0.002, 1.0, "source", _GRIST)
_WHITE = Rates(0.019, 0.0043, 0.4, "source", _GLIOMA)
RATES: dict[str, Rates] = with_nuclei({
    "cortical_grey": _GREY,
    "deep_grey": _GREY,
    "cerebellum_brainstem": replace(_GREY, status="assumption"),
    "white_matter": _WHITE,
    "ms_lesion": replace(_WHITE, status="assumption"),
    "oedema": replace(_WHITE, status="assumption"),
    "stroke": Rates(0.03, 0.0005, 0.2),
    "tumour_rim": Rates(0.036, 0.001, 1.5, "source", _GLIOMA),
    "tumour_core": Rates(0.0, 0.0, 0.05),
    "muscle": Rates(0.003, 0.0, 0.3),
    "blood": Rates(0.0, 0.0, 8.0),
})  # fmt: skip
#: Tissue that pyruvate does not reach within a scan. ASSUMPTION.
_EMPTY = ("background", "gas", "bone", "marrow", "fat", "csf", "ventricle")


@dataclass(frozen=True)
class Bolus:
    """What grey matter is given: ``peak_mm_s`` mmol per litre and second at its highest, ``peak_s`` after ``arrival_s``, as
    ``x^a exp(a (1 - x))`` with ``x`` the time since the arrival over ``peak_s``. ``polarisation`` is that of its carbon as it arrives."""

    peak_mm_s: float = 0.1
    arrival_s: float = 4.0
    peak_s: float = 6.0
    shape: float = 2.0
    polarisation: float = 0.2

    def __post_init__(self) -> None:
        if not (min(self.peak_mm_s, self.peak_s, self.shape) > 0 and self.arrival_s >= 0):
            raise ValueError(f"hyperpolarised_carbon: a bolus needs a size and a time: {self}")
        if not 0 < self.polarisation <= 1:
            raise ValueError("hyperpolarised_carbon: polarisation must be in (0, 1]")

    def rate(self, t: float) -> float:
        x = (t - self.arrival_s) / self.peak_s
        return self.peak_mm_s * x**self.shape * math.exp(self.shape * (1 - x)) if x > 0 else 0.0


@dataclass(frozen=True)
class CarbonProtocol:
    """``frames`` images every ``interval_s`` from ``start_s`` after the injection, of ``matrix`` ``(ny, nx)``, with the flip angle, T1 (s)
    and T2 (ms) of each of :data:`METABOLITES`."""

    frames: int = 20
    interval_s: float = 3.0
    start_s: float = 5.0
    matrix: tuple[int, int] = (16, 16)
    te_ms: float = 30.0
    dwell_us: float = 100.0
    flip_deg: tuple[float, float, float] = (15.0, 30.0, 30.0)
    t1_s: tuple[float, float, float] = (30.0, 25.0, 15.0)
    t2_ms: tuple[float, float, float] = (300.0, 300.0, 300.0)

    def __post_init__(self) -> None:
        if self.frames < 3 or not (self.interval_s > 0 and self.start_s >= 0):
            raise ValueError("hyperpolarised_carbon: needs 3 frames or more and times that grow")
        if any(len(v) != 3 for v in (self.flip_deg, self.t1_s, self.t2_ms)):
            raise ValueError(f"hyperpolarised_carbon: one value for each of {METABOLITES}")
        if not all(0 < v <= 90 for v in self.flip_deg) or min(*self.t1_s, *self.t2_ms) <= 0:
            raise ValueError("hyperpolarised_carbon: flips are in (0, 90] and times positive")

    def sequence(self, metabolite: int, maps: Any) -> Any:
        from spectramr_io.sequence_library import parsed_sequence

        options: dict[str, Any] = {**CARBON.limits(), "dwell_us": self.dwell_us}
        return parsed_sequence(
            "echo_planar", matrix=self.matrix, fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, te_ms=self.te_ms,
            flip_deg=self.flip_deg[metabolite], **options,
        )  # fmt: skip


@dataclass(frozen=True)
class CarbonSeries:
    """``kspace`` complex64 ``(metabolite, frame, coil, ny, nx)``. The truth on the cells of the maps: ``kpl`` in 1/s, and ``magnetisation`` ``(metabolite,
    frame, h, w)``, mM times polarisation just before each excitation."""

    kspace: Any
    kpl: Any
    magnetisation: Any
    protocol: CarbonProtocol
    record: dict = field(default_factory=dict)
    simulated: bool = True


def polarised_share(nucleus: Nucleus, field_t: float, celsius: float = 37.0) -> float:
    """What 1 mmol/l of fully polarised ``nucleus`` counts as density in the scan engine at ``field_t``: over the protons of water, whose thermal
    polarisation at the field that stands for this nucleus is ``h f / 2 k T``."""
    thermal = 6.62607015e-34 * GAMMA_MHZ_T * 1e6 * nucleus.field(field_t)
    thermal /= 2 * 1.380649e-23 * (celsius + 273.15)
    return nucleus.ratio / WATER_PROTONS_MM / thermal


def _tissue_rates(maps: Any, rates: Mapping[str, Rates] | None) -> dict[str, Rates]:
    import torch

    names = maps.label_names
    if lost := sorted(set(rates or {}) - set(names)):
        raise ValueError(f"hyperpolarised_carbon: no tissue {lost}; the maps know {list(names)}")
    table, out, unknown = {**RATES, **(rates or {})}, {}, []
    for i in torch.unique(maps.labels[maps.pd > 0]).tolist():
        if names[i] in table:
            out[names[i]] = table[names[i]]
        elif names[i] not in _EMPTY:
            unknown.append(names[i])
    if unknown:
        raise ValueError(
            f"hyperpolarised_carbon: no rates are held for {', '.join(unknown)}; give {{tissue: Rates(...)}} with rates="
        )
    return out


def _courses(p: CarbonProtocol, bolus: Bolus, k: Any, b1: Any, steps: int) -> Any:
    """``(metabolite, frame, h, w)``: what each excitation finds."""
    import torch

    kpl, kpb, delivery = k
    state = torch.zeros((3, *kpl.shape), dtype=torch.float64, device=kpl.device)
    r1 = [1 / t for t in p.t1_s]
    kept = torch.stack([torch.cos(math.radians(f) * b1) for f in p.flip_deg])
    out, t = [], 0.0
    lose = r1[0] + kpl + kpb

    def slope(s: Any, at: float) -> Any:
        return torch.stack([
            delivery * bolus.rate(at) - lose * s[0], kpl * s[0] - r1[1] * s[1], kpb * s[0] - r1[2] * s[2],
        ])  # fmt: skip

    for frame in range(p.frames):
        until = p.start_s + frame * p.interval_s
        n = max(1, math.ceil((until - t) / p.interval_s * steps)) if until > t else 0
        h = (until - t) / n if n else 0.0
        for _ in range(n):
            a = slope(state, t)
            b = slope(state + h / 2 * a, t + h / 2)
            c = slope(state + h / 2 * b, t + h / 2)
            d = slope(state + h * c, t + h)
            state = state + h / 6 * (a + 2 * b + 2 * c + d)
            t += h
        t = until
        out.append(state)
        state = state * kept
    return torch.stack(out, 1)


def acquire_carbon(
    maps: Any, scanner: Any, protocol: CarbonProtocol, *, noise_seed: int | None, bolus: Bolus | None = None,
    rates: Mapping[str, Rates] | None = None, steps: int = 30,
) -> CarbonSeries:  # fmt: skip
    """The dynamic scan of one slice. ``maps`` and ``scanner`` are those of protons; ``scanner.b1_scale`` changes every flip. ``steps``
    of the fourth-order integration fit into an interval."""
    import torch

    from spectramr_io import _native
    from spectramr_io.many_fields import play_factors
    from spectramr_io.tissue_maps import Slab, TissueMaps

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab) or "nucleus" in maps.record:
        raise ValueError("hyperpolarised_carbon: needs the proton TissueMaps of one slice")
    if maps.flow is not None:
        raise ValueError("hyperpolarised_carbon: flowing blood is not served; replace(maps, flow=None)")  # fmt: skip
    bolus = Bolus() if bolus is None else bolus
    held = _tissue_rates(maps, rates)
    rows = [[getattr(held[n], a) if n in held else 0.0 for n in maps.label_names] for a in ("kpl", "kpb", "delivery")]  # fmt: skip
    table = torch.tensor(rows, dtype=torch.float64, device=maps.pd.device)
    k = table[:, maps.labels.long()] * (maps.pd > 0)
    b1 = torch.as_tensor(scanner.b1_scale, device=maps.pd.device).double().expand(maps.pd.shape)
    found = _courses(protocol, bolus, k, b1, steps) * bolus.polarisation
    share = found * polarised_share(CARBON, maps.field_t)
    # One play of unit density per metabolite, whose cells are then weighted by what each frame finds.
    ones, zero = (maps.pd > 0).to(maps.pd), torch.zeros_like(maps.pd)
    clean = replace(maps, adc=zero, adc_known=False, r2_prime=None, pd=ones)
    out = []
    for m in range(len(METABOLITES)):
        body = CARBON.maps(clean, ones / CARBON.strength, t1_ms=ones * 1e3 * protocol.t1_s[m] + (1 - ones),
                           t2_ms=torch.full_like(ones, protocol.t2_ms[m]), ppm=zero)  # fmt: skip
        seed = None
        if noise_seed is not None:
            seed = _native.derive_seed(int(noise_seed), "hyperpolarised_carbon", [m])
        signal, _ = play_factors(protocol.sequence(m, maps), body, CARBON.scanner(scanner), share[m],
                                 matrix=protocol.matrix, noise_seed=seed)  # fmt: skip
        out.append(_lines(signal, protocol.matrix))
    record = {
        "simulated": "SIMULATED", "bolus": asdict(bolus), "protocol": asdict(protocol), "metabolites": METABOLITES,
        "rates": {name: asdict(r) for name, r in held.items()}, "patient": maps.record,
    }  # fmt: skip
    return CarbonSeries(torch.stack(out), k[0].float(), found.float(), protocol, record)


def _lines(signal: Any, matrix: tuple[int, int]) -> Any:
    """``(..., ny, nx)`` of an echo-planar readout, whose every second line runs back."""
    k = signal.unflatten(-1, matrix).clone()
    k[..., 1::2, :] = k[..., 1::2, :].flip(-1)
    return k


def fit_kpl(series: CarbonSeries, *, threshold: float = 0.1) -> Any:
    """``(ny, nx)`` 1/s: the rate that explains each voxel's lactate by its measured pyruvate, taken as linear between the frames, with
    the nominal flips and T1. NaN where the pyruvate stays below ``threshold`` of its highest."""
    import torch

    p = series.protocol
    image = centred_image(series.kspace[:2])
    weight = image[0].sum(0)
    size = weight.abs().square().sum(0).sqrt()
    # A voxel without any signal has pyruvate 0, below every threshold, and must not spread a NaN.
    both = (image * weight.conj()).real.sum(2) / torch.where(size > 0, size, 1.0)
    sines = [math.sin(math.radians(f)) for f in p.flip_deg[:2]]
    pyruvate, lactate = both[0] / sines[0], both[1] / sines[1]
    dt, r = p.interval_s, 1 / p.t1_s[1]
    keep = math.exp(-r * dt)
    # The integral of exp(-r (dt - s)) times a line from the first to the second value.
    late = (1 - (1 - keep) / (r * dt)) / r
    early = (1 - keep) / r - late
    cosines = [math.cos(math.radians(f)) for f in p.flip_deg[:2]]
    gained = lactate[1:] - keep * cosines[1] * lactate[:-1]
    fed = early * cosines[0] * pyruvate[:-1] + late * pyruvate[1:]
    rate = (gained * fed).sum(0) / fed.square().sum(0)
    top = pyruvate.amax(0)
    return torch.where(top > threshold * top.max(), rate, torch.nan)
