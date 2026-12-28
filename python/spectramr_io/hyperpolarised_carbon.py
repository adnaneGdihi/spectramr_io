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

import numpy as np

from spectramr_io.image_grid import centred_image
from spectramr_io.nuclei import CARBON
from spectramr_io.scan_seeds import scan_seed
from spectramr_io.sequence_encoding import cartesian
from spectramr_io.slice_layout import one_slice
from spectramr_io.tissue_ops import present, refuse_unknown, with_nuclei

__all__ = [
    "METABOLITES", "RATES", "Bolus", "CarbonProtocol", "CarbonSeries", "Rates", "acquire_carbon", "fit_kpl",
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


def _tissue_rates(maps: Any, rates: Mapping[str, Rates] | None) -> dict[str, Rates]:
    refuse_unknown(maps, rates, "hyperpolarised_carbon")
    table = {**RATES, **(rates or {})}
    names = [name for name in present(maps) if name not in _EMPTY or name in table]
    if unknown := [name for name in names if name not in table]:
        raise ValueError(
            f"hyperpolarised_carbon: no rates are held for {', '.join(unknown)}; give {{tissue: Rates(...)}} with rates="
        )
    return {name: table[name] for name in names}


def _intervals(p: CarbonProtocol, bolus: Bolus, table: np.ndarray, steps: int) -> np.ndarray:
    """``(frame, 3, 4, tissue)``: what the time before each frame makes of a unit of each metabolite, and in the last column of the bolus.
    The equations are linear, so this holds for every cell of a tissue whatever its excitations left; ``table`` is ``(kpl, kpb, delivery)``."""
    kpl, kpb, delivery = table
    r1 = [1 / t for t in p.t1_s]
    lose = r1[0] + kpl + kpb
    start = np.repeat(np.eye(3, 4)[..., None], table.shape[1], 2)
    fed = np.zeros((4, table.shape[1]))

    def slope(s: np.ndarray, at: float) -> np.ndarray:
        fed[3] = delivery * bolus.rate(at)
        return np.stack([fed - lose * s[0], kpl * s[0] - r1[1] * s[1], kpb * s[0] - r1[2] * s[2]])

    out, t = [], 0.0
    for frame in range(p.frames):
        until, s = p.start_s + frame * p.interval_s, start
        n = max(1, math.ceil((until - t) / p.interval_s * steps)) if until > t else 0
        h = (until - t) / n if n else 0.0
        for _ in range(n):
            a = slope(s, t)
            b = slope(s + h / 2 * a, t + h / 2)
            c = slope(s + h / 2 * b, t + h / 2)
            s = s + h / 6 * (a + 2 * b + 2 * c + slope(s + h * c, t + h))
            t += h
        t = until
        out.append(s)
    return np.stack(out)


def _courses(p: CarbonProtocol, intervals: Any, maps: Any, b1: Any) -> Any:
    """``(metabolite, frame, h, w)``: what each excitation finds."""
    import torch

    cells, tissue = maps.labels.long(), maps.pd > 0
    kept = torch.stack([torch.cos(math.radians(f) * b1) for f in p.flip_deg])
    state, out = torch.zeros_like(kept), []
    for step in intervals:
        own = step[:, :, cells]
        state = ((own[:, :3] * state).sum(1) + own[:, 3]) * tissue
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

    from spectramr_io.many_fields import play_factors

    one_slice(maps, "hyperpolarised_carbon", protons=True)
    bolus = Bolus() if bolus is None else bolus
    held = _tissue_rates(maps, rates)
    table = np.array([[getattr(held[n], a) if n in held else 0.0 for n in maps.label_names]
                      for a in ("kpl", "kpb", "delivery")])  # fmt: skip
    device = maps.pd.device
    intervals = torch.from_numpy(_intervals(protocol, bolus, table, steps)).to(device)
    b1 = torch.as_tensor(scanner.b1_scale, device=device).double().expand(maps.pd.shape)
    found = _courses(protocol, intervals, maps, b1) * bolus.polarisation
    share = found * CARBON.polarised_share(maps.field_t)
    # One play of unit density per metabolite, whose cells are then weighted by what each frame finds.
    ones = (maps.pd > 0).to(maps.pd)
    out = []
    for m in range(len(METABOLITES)):
        body = CARBON.pool(maps, ones / CARBON.strength, t1_ms=1e3 * protocol.t1_s[m], t2_ms=protocol.t2_ms[m])  # fmt: skip
        seed = scan_seed(noise_seed, "hyperpolarised_carbon", m)
        signal, played = play_factors(protocol.sequence(m, maps), body, CARBON.scanner(scanner), share[m],
                                 matrix=protocol.matrix, noise_seed=seed)  # fmt: skip
        out.append(cartesian(signal, played.k, protocol.matrix, maps.fov_mm))
    record = {
        "simulated": "SIMULATED", "bolus": asdict(bolus), "protocol": asdict(protocol), "metabolites": METABOLITES,
        "rates": {name: asdict(r) for name, r in held.items()}, "patient": maps.record,
    }  # fmt: skip
    kpl = torch.from_numpy(table[0]).to(maps.pd)[maps.labels.long()] * (maps.pd > 0)
    return CarbonSeries(torch.stack(out), kpl, found.float(), protocol, record)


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
