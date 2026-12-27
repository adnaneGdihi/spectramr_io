"""A functional (BOLD) experiment on a simulated brain: a repeated single-shot echo-planar or a
gradient-echo scan of some slices, with the true activation beside the k-space series.

The chain is neural activity -> haemodynamic response (``functional_paradigm``) -> fall of R2* in
the regions (``functional_regions``) -> the played sequence, with the R2' of tissue
(``functional_tissue``), each volume seeing the brain at the time of its own readouts. The series is
made from a few basis plays (``functional_basis``), not by one simulation per volume. Nuisances:
``functional_nuisance``. Not modelled: change of blood flow or volume and its T1 effect, spin-echo
BOLD, motion out of plane or within a volume, spin history. SIMULATED data, every size an ASSUMPTION.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import dispatch
from spectramr_io.functional_basis import frames, play_basis, taylor_bound
from spectramr_io.functional_components import activity, response_record, steady_signal, voxel_truth
from spectramr_io.functional_layout import (
    PHYSIO_WEIGHT,
    checked,
    disturbed,
    heights,
    of_slice,
    physio_weight,
    sample_places,
)
from spectramr_io.functional_noise import draw_noise
from spectramr_io.functional_nuisance import Nuisance, draw_nuisance, draw_poses
from spectramr_io.functional_paradigm import Rest, hrf_kernel, region_courses, task_response
from spectramr_io.functional_play import shared_basis
from spectramr_io.functional_regions import FunctionalSpec, placed_regions, truth_maps
from spectramr_io.functional_tissue import (
    OTHER_3T,
    R2_PRIME_3T,
    check_r2_prime,
    chosen_t2_prime,
    published_record,
)
from spectramr_io.patient_field import carry_b0
from spectramr_io.sequence_library import parsed_sequence, write_sequence

__all__ = ["FIELDS", "FunctionalProtocol", "FunctionalSeries", "functional_series"]

_FAMILIES = ("echo_planar", "gradient_echo")
#: What the map of the off-resonance goes with when the head moves.
FIELDS = ("head", "scanner")
#: What of the record is assumed rather than measured.
_ASSUMED = (
    "functional.amplitude_per_s", "functional.hrf", "r2_prime_per_s_3t", "physio_weight",
    "nuisance sizes", "linear field scaling of R2* and R2'",
)  # fmt: skip


@dataclass(frozen=True)
class FunctionalProtocol:
    """``volumes`` volumes of the slices. ``echo_planar``: one excitation per slice and volume, a
    volume every ``tr_s``. ``gradient_echo`` (slow): one line per ``line_tr_ms``, slices one after
    the other. ``slice_order`` is ``interleaved`` (even slices first) or ``sequential``."""

    volumes: int
    matrix: tuple[int, int] = (64, 64)
    fov_mm: tuple[float, float] = (224.0, 224.0)
    family: str = "echo_planar"
    te_ms: float = 35.0
    tr_s: float | None = None
    line_tr_ms: float | None = None
    flip_deg: float = 77.0
    slice_order: str = "interleaved"
    dwell_us: float = 4.0

    def __post_init__(self) -> None:
        if self.family not in _FAMILIES:
            raise ValueError(f"unknown family {self.family!r}; known: {list(_FAMILIES)}")
        if self.slice_order not in ("interleaved", "sequential"):
            raise ValueError(f"unknown slice_order {self.slice_order!r}")
        if not isinstance(self.volumes, int) or self.volumes < 1:
            raise ValueError(f"volumes must be a positive int, got {self.volumes!r}")
        epi = self.family == "echo_planar"
        if epi and (self.tr_s is None or self.line_tr_ms is not None):
            raise ValueError("echo_planar takes tr_s and no line_tr_ms")
        if not epi and (self.line_tr_ms is None or self.tr_s is not None):
            raise ValueError("gradient_echo takes line_tr_ms and no tr_s")

    def volume_s(self, slices: int) -> float:
        if self.family == "echo_planar":
            return float(self.tr_s)
        return slices * self.matrix[0] * float(self.line_tr_ms) * 1e-3

    def options(self, slice_mm: float) -> dict:
        return {
            "matrix": self.matrix, "fov_mm": self.fov_mm, "slice_mm": slice_mm,
            "dwell_us": self.dwell_us, "te_ms": self.te_ms, "flip_deg": self.flip_deg,
            "tr_ms": self.tr_s * 1e3 if self.family == "echo_planar" else self.line_tr_ms,
        }  # fmt: skip

    def sequence(self, slice_mm: float) -> Any:
        return parsed_sequence(self.family, **self.options(slice_mm))

    def text(self, slice_mm: float) -> str:
        """The Pulseq file of :meth:`sequence`."""
        return write_sequence(self.family, **self.options(slice_mm))


@dataclass(frozen=True)
class FunctionalSeries:
    """``kspace`` complex64 ``(volume, slice, coil, ny, nx)``, centred, on the maps' device.

    Truth (maps as ``functional_regions.truth_maps``, on the image grid at the pose of volume 0):
    ``activation``, ``amplitude_per_s``, ``region_fraction``; ``courses`` ``(volume, slice,
    region)``, the true fall of R2* (1/s) of each region at the echo time of that slice;
    ``design`` ``(volume, slice, condition or network)``, the regressors a GLM would use (task:
    the response without the spread between regions); ``slice_times_s`` ``(volume, slice)``;
    ``motion`` ``(volume, 3)`` tx, ty (mm), rz (deg); ``b0_shift_hz`` ``(volume, slice)``, the
    uniform field added to the scanner's static ``b0_hz`` at the echo time; ``noise_ratio``
    ``(slice, ny, nx)``, the physiological noise over the signal at the echo time, None without
    ``Nuisance.noise``. ``percent_change`` ``(slice, ny, nx)``: the change of a voxel's signal at the
    echo time at sustained activity (rest: at one standard deviation), %, veins included, without the
    field; ``vein_fraction`` ``(slice, ny, nx)`` and ``vein_courses`` ``(volume, slice, region)``, None
    without ``FunctionalSpec.veins``; ``correlation`` ``(region, region)`` of a :class:`Rest`."""

    kspace: Any
    activation: Any
    amplitude_per_s: Any
    region_fraction: Any
    courses: Any
    design: Any
    slice_times_s: Any
    motion: Any
    b0_shift_hz: Any
    record: dict
    simulated: bool = True
    noise_ratio: Any = None
    percent_change: Any = None
    vein_fraction: Any = None
    vein_courses: Any = None
    correlation: Any = None

    def magnitude(self) -> Any:
        """Root-sum-of-squares images ``(volume, slice, ny, nx)`` of the fully sampled series."""
        import torch

        axes = (-2, -1)
        image = torch.fft.ifftshift(self.kspace, dim=axes)
        image = torch.fft.fftshift(torch.fft.ifft2(image, norm="ortho"), dim=axes)
        return image.abs().square().sum(2).sqrt()


def functional_series(
    maps: Any,
    scanner: Any,
    protocol: FunctionalProtocol,
    spec: FunctionalSpec,
    *,
    noise_seed: int | None,
    nuisance: Nuisance | None = None,
    r2_prime: str | bool = "published",
    order: int = 2,
    method: str = "shared",
    field: str = "head",
    threads: int | None = None,
) -> FunctionalSeries:
    """Run the experiment ``spec`` on the slices ``maps`` (a ``TissueMaps`` or a sequence, as
    ``render_volume`` gives) on ``scanner``. ``scanner.b0_hz`` and ``b1_scale`` are numbers,
    ``(h, w)`` or ``(slices, h, w)``; ``b0_spread_hz`` ``(3, h, w)`` or ``(3, slices, h, w)``.
    ``noise_seed=None`` adds no noise. ``r2_prime`` is ``"published"``, from the measured T2* of 0.5
    to 7 T (``functional_tissue``), ``"assumed"``, the table before it, or False. ``order`` is the
    number of terms of ``functional_basis``. ``method="shared"`` is one play by tissue for all basis
    images and poses (``functional_play``); the methods of ``play`` take one play each, many times
    slower for a head that moves. ``"tissues"``, the default before, agrees within the error of its fit.
    ``field="head"`` moves the map ``scanner.b0_hz`` with the head, whose tissue makes it;
    ``"scanner"``, the default before, leaves it in place while the head moves through it."""
    import torch

    maps = list(maps) if isinstance(maps, (list, tuple)) else [maps]
    nuisance = Nuisance() if nuisance is None else nuisance
    checked(maps, scanner, protocol, order)
    if field not in FIELDS:
        raise ValueError(f"functional_series: field must be one of {FIELDS}, got {field!r}")
    check_r2_prime(r2_prime, float(maps[0].field_t))
    device, slices = maps[0].pd.device, len(maps)
    thick = float(maps[0].slice_mm)
    seq = protocol.sequence(thick)
    events = seq.timeline()
    ny, nx = protocol.matrix
    # Times within a slice: each sample since its excitation, each readout since the first pulse.
    since = np.concatenate([e.sample_times_s - e.t_excitation_s for e in events])
    within = np.array([e.sample_times_s.mean() for e in events]) - events[0].t_excitation_s
    place = sample_places(events, protocol)
    volume_s = protocol.volume_s(slices)
    slot = volume_s / slices
    if protocol.family == "echo_planar" and since.max() > slot:
        raise ValueError(
            f"tr_s {protocol.tr_s} is too short for {slices} slices, each read up to "
            f"{since.max() * 1e3:.1f} ms after its excitation"
        )
    ranks = range(slices)
    if protocol.slice_order == "interleaved":
        ranks = np.argsort([*range(0, slices, 2), *range(1, slices, 2)]).tolist()
    starts = volume_s * np.arange(protocol.volumes)[:, None] + slot * np.asarray(ranks)[None]
    when = starts[..., None] + within  # (volume, slice, readout)
    at_echo = starts + protocol.te_ms * 1e-3
    every = np.concatenate([when, at_echo[..., None]], -1)

    masks, places = placed_regions(maps, spec)
    count = len(masks)
    conditions = spec.conditions(count)
    amplitude, sizes = spec.amplitudes(float(maps[0].field_t))
    parts = activity(maps, spec, masks, amplitude, every)
    cells, course = parts.cells, parts.falls
    prime = [chosen_t2_prime(m, r2_prime) for m in maps]
    other = draw_nuisance(nuisance, every, volume_s * protocol.volumes)
    poses = draw_poses(nuisance.motion, protocol.volumes, nuisance.seed, protocol.tr_s)
    drawn = None
    if nuisance.noise is not None:
        drawn = draw_noise(nuisance.noise, maps, heights(maps), every, nuisance.seed)
    physio = bool(np.any(other["r2_per_s"]))
    of_readout = np.repeat(np.arange(len(events)), [len(e.k) for e in events])
    t = torch.as_tensor(since, device=device, dtype=torch.float64)

    kspace, worst = None, 0.0
    levels = np.empty((protocol.volumes, slices, len(since)), np.float32)
    for s, slice_maps in enumerate(maps):
        here = torch.nonzero(cells[:, s].flatten(1).any(1)).flatten().tolist()
        weights = [cells[q, s].float() for q in here]
        orders = [order + parts.more[q] for q in here]
        # Inside a region the grey weight of the physiology is 1, and it rides on the region.
        c = course[:, s, :-1][..., here] - (other["r2_per_s"][:, s, :-1, None] if physio else 0.0)
        if physio:
            rest = physio_weight(slice_maps) * ~masks[:, s].any(0)
            weights.append(rest)
            orders.append(1)
            c = np.concatenate([c, -other["r2_per_s"][:, s, :-1, None]], -1)
        # A fall of R2* is positive, so a rise of the physiological R2* counts against it.
        c = torch.as_tensor(c[:, of_readout], device=device, dtype=torch.float64)
        if drawn is not None:
            c = torch.cat([c, drawn.falls(s, of_readout, t)], -1)
            weights += list(drawn.weights[:, s])
            orders += [1] * len(drawn.weights)
        for q, m in enumerate(orders):
            worst = max(worst, taylor_bound(float((c[..., q] * t).abs().max()), m))
        kw = {
            "matrix": protocol.matrix,
            "threads": threads,
            "t2_prime_ms": prime[s],
        }
        this = of_slice(scanner, s, slices, slice_maps)
        # A number stays with the scanner.
        if field == "head" and poses.any() and isinstance(this.b0_hz, torch.Tensor):
            own = 0.0 if slice_maps.b0_hz is None else slice_maps.b0_hz
            slice_maps, this = carry_b0(slice_maps, this.b0_hz + own), replace(this, b0_hz=0.0)
        out = None
        distinct, of_pose = np.unique(poses, axis=0, return_inverse=True)
        if method == "shared":
            basis, played = shared_basis(
                protocol.text(thick), slice_maps, weights, this, distinct, **kw
            )
            out = frames(basis, c, t, orders, torch.as_tensor(of_pose.reshape(-1), device=device))
            distinct = ()
        for pose in distinct:
            rows = np.flatnonzero((poses == pose).all(1))
            basis, played = play_basis(
                seq, slice_maps, weights, this, tuple(pose.tolist()), method=method, **kw
            )
            made = frames(basis, c[torch.as_tensor(rows, device=device)], t, orders)
            if out is None:
                out = made.new_empty((protocol.volumes, *made.shape[1:]))
            out[torch.as_tensor(rows, device=device)] = made
        out = disturbed(out, other, s, of_readout, t)
        levels[:, s] = np.repeat(played.noise_std, played.samples)
        if kspace is None:
            kspace = out.new_empty((protocol.volumes, slices, *out.shape[1:]))
        kspace[:, s] = out

    coils = kspace.shape[2]
    if noise_seed is not None:
        flat = kspace.permute(2, 0, 1, 3).reshape(coils, -1).contiguous()
        level = torch.from_numpy(levels.reshape(-1)).to(device)
        flat = dispatch.op("scanner_twin:noise", flat, level, seed=int(noise_seed), threads=threads)
        kspace = flat.reshape(coils, protocol.volumes, slices, -1).permute(1, 2, 0, 3)
    grid = torch.zeros((*kspace.shape[:3], ny * nx), dtype=kspace.dtype, device=device)
    grid[..., torch.as_tensor(place, device=device)] = kspace
    truth = truth_maps(masks, amplitude, maps[0].oversample)
    truth |= voxel_truth(
        parts, steady_signal(maps, protocol, prime), protocol.te_ms, maps[0].oversample, spec
    )
    at_te = torch.as_tensor(course[..., -1, :], dtype=torch.float32, device=device)
    return FunctionalSeries(
        kspace=grid.reshape(*grid.shape[:3], ny, nx),
        **truth,
        courses=at_te[..., :count],
        vein_courses=None if parts.veins is None else at_te[..., count:],
        design=torch.as_tensor(
            _design(spec, conditions, at_echo), dtype=torch.float32, device=device
        ),
        slice_times_s=starts,
        motion=poses,
        b0_shift_hz=other["b0_hz"][..., -1],
        noise_ratio=None if drawn is None else drawn.ratio_map(maps, protocol.te_ms * 1e-3),
        record={
            **_record(protocol, spec, nuisance, slices, order, worst, r2_prime, method, field),
            "amplitude": sizes,
            "places": places,
            "responses": response_record(spec, count),
            "veins": parts.veins,
            "physiological_noise": None if drawn is None else drawn.record,
            "r2_prime_published": published_record(maps) if r2_prime == "published" else None,
        },
    )


def _design(spec: Any, conditions: list[int], at_echo: np.ndarray) -> np.ndarray:
    if isinstance(spec.paradigm, Rest):
        # The shared fluctuation of each network: the mean course of its regions.
        courses = region_courses(spec.paradigm, spec.hrf, conditions, at_echo, spec.seed)
        of = np.asarray(conditions)
        nets = range(spec.paradigm.networks)
        return np.stack([courses[..., of == n].mean(-1) for n in nets], -1)
    kernel = hrf_kernel(spec.hrf)
    return np.stack([task_response(e, kernel, at_echo) for e in spec.paradigm], -1)


def _record(
    protocol: Any, spec: Any, nuisance: Any, slices: int, order: int, worst: float,
    r2_prime: Any, method: str, field: str,
) -> dict:  # fmt: skip
    given = asdict(replace(spec, masks=None))
    given["masks"] = None if spec.masks is None else "given"
    return {
        "simulated": "SIMULATED",
        "protocol": asdict(protocol),
        "slices": slices,
        "volume_s": protocol.volume_s(slices),
        "functional": given,
        "paradigm_kind": "rest" if isinstance(spec.paradigm, Rest) else "task",
        "nuisance": asdict(nuisance),
        "r2_prime": r2_prime,
        # Of "published", for the tissues whose T2* was not measured.
        "r2_prime_per_s_3t": {**R2_PRIME_3T, "other": OTHER_3T} if r2_prime else None,
        "physio_weight": PHYSIO_WEIGHT,
        "taylor_order": order,
        "taylor_bound": worst,
        "method": method,
        "field": field,
        "assumptions": list(_ASSUMED),
    }
