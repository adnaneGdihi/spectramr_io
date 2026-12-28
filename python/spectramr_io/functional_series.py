"""A functional (BOLD) experiment on a simulated brain: a repeated single-shot echo-planar or a
gradient-echo scan of some slices, with the true activation beside the k-space series.

The chain is neural activity -> haemodynamic response (``functional_paradigm``) -> fall of R2* in
the regions (``functional_regions``) -> the played sequence, with the R2' of tissue
(``functional_tissue``), each volume seeing the brain at the time of its own readouts. The series is
made from a few basis plays (``functional_basis``), not by one simulation per volume. Nuisances: ``functional_nuisance``; blood
flow and volume: ``functional_balloon``; several echoes: ``functional_echoes``. Not modelled:
motion out of plane or within a volume, spin history. SIMULATED data, every size an ASSUMPTION.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import dispatch
from spectramr_io.functional_balloon import Balloon
from spectramr_io.functional_basis import frames, play_basis, taylor_bound
from spectramr_io.functional_components import (
    activity,
    response_record,
    steady_contrast,
    steady_signal,
    voxel_truth,
)
from spectramr_io.functional_layout import (
    R2_SHARE,
    checked,
    decay_times,
    disturbed,
    heights,
    of_slice,
    physio_weight,
    sample_places,
)
from spectramr_io.functional_noise import draw_noise
from spectramr_io.functional_nuisance import Nuisance, draw_nuisance, draw_poses
from spectramr_io.functional_play import shared_basis
from spectramr_io.functional_protocol import FunctionalProtocol
from spectramr_io.functional_record import blood_courses, design, series_record
from spectramr_io.functional_regions import FunctionalSpec, placed_regions, truth_maps
from spectramr_io.functional_tissue import (
    check_r2_prime,
    chosen_t2_prime,
    published_record,
)
from spectramr_io.patient_field import carry_b0

__all__ = ["FIELDS", "FunctionalProtocol", "FunctionalSeries", "functional_series"]

#: What the map of the off-resonance goes with when the head moves.
FIELDS = ("head", "scanner")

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
    without ``FunctionalSpec.veins``; ``correlation`` ``(region, region)`` of a :class:`Rest`. ``blood`` of a ``Balloon``:
    ``{"flow", "volume", "deoxyhaemoglobin"}``, each ``(volume, slice, region)`` over rest, at the echo time."""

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
    blood: dict[str, Any] | None = None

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
    balloon: Balloon | None = None,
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
    ``"scanner"``, the default before, leaves it in place while the head moves through it. With a ``balloon`` the responses are those of the
    blood flow, from which the fall of R2* follows (``functional_balloon``)."""
    import torch

    maps = list(maps) if isinstance(maps, (list, tuple)) else [maps]
    nuisance = Nuisance() if nuisance is None else nuisance
    checked(maps, scanner, protocol, order)
    if field not in FIELDS:
        raise ValueError(f"functional_series: field must be one of {FIELDS}, got {field!r}")
    check_r2_prime(r2_prime, float(maps[0].field_t))
    if protocol.refocused and spec.veins is not None and spec.veins.spin_echo is None:
        raise ValueError(
            "functional_series: a spin echo refocuses the field around veins, whose own fall of R2 has no value here; "
            "give Veins(spin_echo=), leave FunctionalSpec.veins out or use echo_planar"
        )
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
    if protocol.tr_s is not None and since.max() > slot:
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
    parts = activity(maps, spec, masks, amplitude, every, balloon, steady_contrast(protocol), protocol.refocused)
    cells, course = parts.cells, parts.falls
    prime = [chosen_t2_prime(m, r2_prime) for m in maps]
    other = draw_nuisance(nuisance, every, volume_s * protocol.volumes)
    poses = draw_poses(nuisance.motion, protocol.volumes, nuisance.seed, protocol.tr_s)
    drawn = None
    if nuisance.noise is not None:
        drawn = draw_noise(nuisance.noise, maps, heights(maps), every, nuisance.seed)
    physio = bool(np.any(other["r2_per_s"]))
    of_readout = np.repeat(np.arange(len(events)), [len(e.k) for e in events])
    t, turned = (
        torch.as_tensor(v, device=device, dtype=torch.float64)
        for v in decay_times(protocol, since)
    )
    te_ms = protocol.te_ms * (R2_SHARE if protocol.refocused else 1.0)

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
        gains = None
        if parts.gains is not None:
            gains = torch.ones_like(c)
            own = parts.gains[:, s, :-1][..., here][:, of_readout]
            gains[..., : len(here)] = torch.as_tensor(own, device=device)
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
            of = torch.as_tensor(of_pose.reshape(-1), device=device)
            out = frames(basis, c, t, orders, of, gains)
            distinct = ()
        for pose in distinct:
            rows = np.flatnonzero((poses == pose).all(1))
            basis, played = play_basis(
                seq, slice_maps, weights, this, tuple(pose.tolist()), method=method, **kw
            )
            some = torch.as_tensor(rows, device=device)
            own = None if gains is None else gains[some]
            made = frames(basis, c[some], t, orders, gains=own)
            if out is None:
                out = made.new_empty((protocol.volumes, *made.shape[1:]))
            out[some] = made
        out = disturbed(out, other, s, of_readout, turned)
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
        parts, steady_signal(maps, protocol, prime), te_ms, maps[0].oversample, spec
    )
    at_te = torch.as_tensor(course[..., -1, :], dtype=torch.float32, device=device)
    return FunctionalSeries(
        kspace=grid.reshape(*grid.shape[:3], ny, nx),
        **truth,
        courses=at_te[..., :count],
        vein_courses=None if parts.veins is None else at_te[..., count:],
        design=torch.as_tensor(
            design(spec, conditions, at_echo), dtype=torch.float32, device=device
        ),
        slice_times_s=starts,
        motion=poses,
        b0_shift_hz=other["b0_hz"][..., -1],
        noise_ratio=None if drawn is None else drawn.ratio_map(maps, te_ms * 1e-3),
        blood=blood_courses(parts.state, device),
        record={
            **series_record(protocol, spec, nuisance, slices, order, worst, r2_prime, method, field),
            "amplitude": sizes,
            "places": places,
            "responses": response_record(spec, count),
            "veins": parts.veins,
            "balloon": None if balloon is None else balloon.record(amplitude, float(maps[0].field_t)),
            "physiological_noise": None if drawn is None else drawn.record,
            "r2_prime_published": published_record(maps) if r2_prime == "published" else None,
        },
    )
