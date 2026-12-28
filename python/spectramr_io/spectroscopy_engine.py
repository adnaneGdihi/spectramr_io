r"""The sum of free induction decays over the object cells behind ``spectroscopy`` and ``phosphorus``. SIMULATED.

:func:`acquire` takes the maps, a scanner and a :class:`Readout` that says which :class:`Pool` of molecules a tissue holds, what is left of the
magnetisation and what the pulses make of it. It knows no metabolite and no sequence by name.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

from spectramr_io import _native, dispatch
from spectramr_io.dispatch import exact_products
from spectramr_io.nuclei import PROTON, WATER_PROTONS_MM, Nucleus
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_twin import ScannerCondition, object_coils
from spectramr_io.tissue_maps import Slab, TissueMaps, fat_cells

__all__ = ["Decays", "Pool", "Readout", "acquire", "cell_positions", "layers_of", "pools_decay"]


class Pool(NamedTuple):
    """Molecules of one kind in one tissue: ``lines`` ``(Hz, amplitude per molecule)``, ``mm`` how many, and their relaxation."""

    name: str
    mm: float
    t1_ms: float
    t2_ms: float
    lines: tuple[Any, Any]
    #: How much wider than its T2 a line is, Hz: couplings that an echo would refocus in part, so none of it acts during the echo time.
    width_hz: float = 0.0


@dataclass(frozen=True)
class Readout:
    """``samples`` at ``bandwidth_hz``, ``averages`` of them added up, every ``tr_ms``. ``linewidth_hz`` widens every line (Lorentzian) by what
    the field of the maps does not hold."""

    tr_ms: float = 2000.0
    samples: int = 2048
    bandwidth_hz: float = 2000.0
    averages: int = 1
    linewidth_hz: float = 0.0
    nucleus: Nucleus = field(default=PROTON, kw_only=True)

    def __post_init__(self) -> None:
        for name in ("tr_ms", "samples", "bandwidth_hz", "averages"):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ValueError(
                    f"spectroscopy: {name} must be positive, got {getattr(self, name)}"
                )
        if not self.linewidth_hz >= 0:
            raise ValueError(f"spectroscopy: linewidth_hz must be >= 0, got {self.linewidth_hz}")
        if self.tr_ms < 1e3 * self.samples / self.bandwidth_hz:
            raise ValueError("spectroscopy: the readout is longer than tr_ms")

    #: Echo time, or the delay from the excitation to the first sample.
    te_ms = 0.0
    #: The shift on the axis of a spectrum that has the Larmor frequency.
    zero_ppm = 0.0
    #: Share of the water (of the maps) in the signal.
    water_residual = 0.0

    def left(self, t1_ms: Any) -> Any:
        """The longitudinal magnetisation that the excitation finds, over that at rest; ``t1_ms`` a float or a tensor."""
        raise NotImplementedError

    def flip(self, b1: Any) -> Any:
        """The share of it that ``b1`` times the nominal pulses turn into signal."""
        raise NotImplementedError

    def pools(self, tissue: str, f0_mhz: float, concentrations: Any) -> list[Pool]:
        """What ``tissue`` holds, or a ``ValueError`` that names it."""
        raise NotImplementedError

    def note(self, tissue: str, concentrations: Any) -> dict:
        """The values behind :meth:`pools`, with their sources."""
        raise NotImplementedError


class Decays(NamedTuple):
    """``signal`` ``(coil, voxel, sample)``, ``t_s``, the Larmor frequency, the noise per component, ``held`` ``{metabolite: (layer, h, w) mM}`` and the record."""

    signal: Any
    t_s: Any
    f0_mhz: float
    noise_std: float
    held: dict[str, Any]
    record: dict


def layers_of(maps: Any) -> tuple[TissueMaps, ...]:
    """The slices of a slice, a Slab or a sequence of slices."""
    layers = maps.layers if isinstance(maps, Slab) else maps
    layers = (layers,) if isinstance(layers, TissueMaps) else tuple(layers)
    if not layers or not all(isinstance(m, TissueMaps) and not isinstance(m, Slab) for m in layers):
        raise ValueError(
            "spectroscopy: needs the TissueMaps of a slice, a Slab or a sequence of slices"
        )
    whole = [maps] if isinstance(maps, TissueMaps) else []
    if any(key in m.record for m in (*whole, *layers) for key in ("pools", "nucleus")):
        raise ValueError("spectroscopy: these maps hold pools of a slice, not the slice")
    return layers


def cell_positions(maps: TissueMaps) -> Any:
    """``(3, h, w)`` mm of the cells of a slice."""
    (h, w), os = maps.pd.shape, maps.oversample
    return positions((h, w), (h // os, w // os), maps.fov_mm, device=maps.pd.device)


def _checked(layers: tuple[TissueMaps, ...], scanner: ScannerCondition, sequence: Readout) -> None:
    first = layers[0]
    for m in layers:
        if (m.pd.shape, m.fov_mm, m.label_names) != (
            first.pd.shape,
            first.fov_mm,
            first.label_names,
        ):
            raise ValueError("spectroscopy: the slices differ in grid, field of view or labels")
        if m.field_t != scanner.field_t:
            raise ValueError(
                f"spectroscopy: scanner.field_t {scanner.field_t} is not the maps' {m.field_t}"
            )
        if m.flow is not None:
            raise ValueError("spectroscopy: flowing blood is not served; replace(maps, flow=None)")
    for name in ("errors", "b0_spread_hz", "digitiser"):
        if getattr(scanner, name) is not None:
            raise ValueError(f"spectroscopy: scanner.{name} is not served; take it off")
    if not isinstance(sequence, Readout):
        raise TypeError(
            f"spectroscopy: sequence must be a Press or PulseAcquire, got {type(sequence).__name__}"
        )


def _sums(weight: Any, hz: Any, encode: Any, coils: Any, t: Any) -> Any:
    """``(coil, voxel, sample)``: ``sum_r coils weight encode exp(2 pi i hz t)``. The time is split into a coarse and a fine step, so that
    the work is matrix products and only the square root of the samples needs an exponential."""
    import torch

    n = len(t)
    fine = math.isqrt(n - 1) + 1
    coarse = -(-n // fine)
    turn = lambda s: torch.exp(2j * math.pi * torch.outer(s, hz)).to(torch.complex64)  # noqa: E731
    left = (coils[:, None] * turn(t[::fine])[None]).mul_(weight).flatten(0, 1)
    out = left.new_empty((fine, coils.shape[0], coarse, encode.shape[1]))
    with exact_products(left):
        for i, step in enumerate(turn(t[:fine])):
            out[i] = ((left * step) @ encode).unflatten(0, (-1, coarse))
    return out.permute(1, 3, 2, 0).flatten(2)[..., :n]


def _refuse_folding(name: str, hz: Any, sequence: Readout) -> None:
    """A line beyond half the bandwidth would come back at another shift; a receiver's filter would take it away. The field of
    the maps is not counted."""
    far = max((abs(float(v)) for v in hz), default=0.0)
    if far >= sequence.bandwidth_hz / 2:
        raise ValueError(
            f"spectroscopy: {name} lies {far:.0f} Hz from the centre and folds at bandwidth_hz "
            f"{sequence.bandwidth_hz:g}; it needs more than {2 * far:.0f}"
        )


def pools_decay(pools: list[Pool], sequence: Readout, t: Any) -> Any:
    """The decay of a cell of unit weight that holds ``pools``, complex64."""
    import torch

    out = torch.zeros(len(t), dtype=torch.complex128, device=t.device)
    for p in pools:
        hz, amount = (torch.as_tensor(x, device=t.device) for x in p.lines)
        lines = torch.exp(2j * math.pi * torch.outer(t, hz)) @ amount.to(torch.complex128)
        size = p.mm / WATER_PROTONS_MM * float(sequence.left(p.t1_ms))
        decay = size * lines * torch.exp(-(1e3 * t + sequence.te_ms) / p.t2_ms)
        out += decay if p.width_hz == 0 else decay * torch.exp(-math.pi * p.width_hz * t)
    return (out * sequence.nucleus.strength).to(torch.complex64)


class _Cells:
    """The object of ``layers`` as one list of cells, with what the scanner does to each."""

    def __init__(
        self, layers: tuple[TissueMaps, ...], scanner: ScannerCondition, sequence: Readout
    ) -> None:
        import torch

        self.first, n = layers[0], len(layers)
        shape, os, device = self.first.pd.shape, self.first.oversample, self.first.pd.device
        matrix = (shape[0] // os, shape[1] // os)
        b0 = torch.as_tensor(scanner.b0_hz, device=device).double().expand(shape)
        fields = [b0 if m.b0_hz is None else b0 + m.b0_hz for m in layers]
        self.hz = torch.stack(fields).flatten() * sequence.nucleus.ratio
        self.where = cell_positions(self.first)
        self.coils = object_coils(scanner, self.first, matrix).flatten(1).repeat(1, n)
        b1 = torch.as_tensor(scanner.b1_scale, device=device).float().expand(shape)
        self.weight = sequence.flip(b1).flatten().repeat(n)
        self.t1_ms, self.t2_ms, self.pd, self.ppm, self.labels = (
            torch.stack([getattr(m, name) for m in layers]).flatten()
            for name in ("t1_ms", "t2_ms", "pd", "ppm", "labels")
        )
        self.fat = fat_cells(self)


def acquire(
    maps: Any, scanner: ScannerCondition, sequence: Readout, encode: Callable[[Any], Any],
    volume_mm3: float, *, noise_seed: int | None, concentrations: Mapping | None,
) -> Decays:  # fmt: skip
    """``encode(where)`` ``(h, w, voxel)`` complex64 is the weight of each cell of a slice in each voxel or phase encode, over the
    cells ``(3, h, w)`` mm; it adds to 1 over a uniform object. ``volume_mm3`` is the volume that counts 1."""
    import torch

    layers = layers_of(maps)
    _checked(layers, scanner, sequence)
    cells = _Cells(layers, scanner, sequence)
    nucleus, names = sequence.nucleus, layers[0].label_names
    if lost := sorted(set(concentrations or {}) - set(names)):
        raise ValueError(f"spectroscopy: no tissue {lost}; the maps know {list(names)}")
    pd, labels = cells.pd, cells.labels
    t = (
        torch.arange(sequence.samples, dtype=torch.float64, device=pd.device)
        / sequence.bandwidth_hz
    )
    f0 = nucleus.gamma_mhz_t * float(scanner.field_t)
    weights = encode(cells.where).flatten(0, 1).repeat(len(layers), 1) / len(layers)
    seen = (pd > 0) & (weights != 0).any(1)
    signal = pd.new_zeros((len(cells.coils), weights.shape[1], len(t)), dtype=torch.complex64)
    held: dict[str, Any] = {}
    note = {}
    for i in torch.unique(labels[seen]).tolist():
        name, at = names[i], (seen & (labels == i)).nonzero()[:, 0]
        hz, coils, kept, weight = cells.hz[at], cells.coils[:, at], weights[at], cells.weight[at]
        rate = (
            math.pi * sequence.linewidth_hz
            + (layers[0].r2_prime or {}).get(name, 0.0) * nucleus.ratio
        )
        damp = torch.exp(-rate * t)
        if pools := sequence.pools(name, f0, concentrations):
            for p in pools:
                if p.mm:
                    _refuse_folding(p.name, p.lines[0], sequence)
            signal += _sums(weight, hz, kept, coils, t) * (
                pools_decay(pools, sequence, t) * damp
            ).to(signal)
            note[name] = sequence.note(name, concentrations)
            for p in pools:
                held.setdefault(p.name, torch.zeros_like(pd))[labels == i] = p.mm
        if nucleus is PROTON:
            _add_water_and_fat(signal, cells, sequence, at, (weight, hz, kept, coils), damp, t, f0)
    record = {
        "simulated": "SIMULATED",
        "nucleus": nucleus.name,
        "tissues": note,
        "patient": layers[0].record,
    }
    gain = _native.scanner_snr_gain(
        nucleus.field(scanner.field_t), float(scanner.noise_crossover_t)
    )
    seconds = sequence.averages / sequence.bandwidth_hz
    seen = replace(scanner, field_t=nucleus.field(scanner.field_t))
    noise = 1.0 / (seen.snr0_at_3t * gain * volume_mm3 * math.sqrt(seconds))
    if noise_seed is not None:
        flat = signal.reshape(signal.shape[0], -1)
        std = flat.real.new_full((flat.shape[1],), noise)
        flat = dispatch.op("scanner_twin:noise", flat, std, seed=noise_seed, threads=None)
        signal = flat.reshape(signal.shape)
    shape = (len(layers), *layers[0].pd.shape)
    return Decays(signal, t, f0, noise, {k: v.reshape(shape) for k, v in held.items()}, record)


def _add_water_and_fat(
    signal: Any, cells: _Cells, sequence: Readout, at: Any, own: tuple, damp: Any, t: Any, f0: float
) -> None:
    """The cells' own water, suppressed, and their fat, which is not. The decay after the echo is that of their mean T2."""
    import torch

    t1, t2, amount, ppm = (x[at] for x in (cells.t1_ms, cells.t2_ms, cells.pd, cells.ppm))
    share = torch.where(cells.fat[at], 1.0, float(sequence.water_residual))
    if not bool((share > 0).any()):
        return
    _refuse_folding("fat or water", [(ppm.abs() * (share > 0)).max() * f0], sequence)
    level = amount * sequence.left(t1) * torch.exp(-sequence.te_ms / t2) * share
    weight, hz, kept, coils = own
    t2_mean = (level.abs() * t2).sum() / level.abs().sum()
    decay = damp * torch.exp(-1e3 * t / t2_mean)
    signal += _sums(weight * level, hz + ppm.double() * f0, kept, coils, t) * decay.to(signal)
