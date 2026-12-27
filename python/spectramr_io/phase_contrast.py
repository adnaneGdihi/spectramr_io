"""A phase-contrast scan of a patient with a velocity field, and its truth. SIMULATED.

:func:`acquire_phase_contrast` plays one ``phase_contrast`` file per encoding (and per heart phase of
a gated cine) and returns k-space with the true velocity on the image grid.
:func:`reconstruct_velocity` turns it into velocity with the library's solvers (``pc_velocity``,
``pc_unwrap``, ``pc_background``). Velocities beyond ``venc`` wrap. The background phase of eddy
currents and concomitant fields comes from ``ScannerCondition`` and stays in the data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.flow_moments import echo_moments
from spectramr_io.scanner_twin import ScannerCondition, object_coils, play
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.velocity_field import VelocityField, flowing_frames

__all__ = ["PhaseContrast", "acquire_phase_contrast", "reconstruct_velocity"]


@dataclass(frozen=True)
class PhaseContrast:
    """``kspace`` ``(phase, encoding, coil, ny, nx)`` complex64 centred; ``velocity_cm_s`` the truth
    ``(phase, axis, ny, nx)`` along ``axes``, the mean over the lumen in each voxel, unwrapped;
    ``vessel_mask`` bool and ``blood_fraction`` ``(ny, nx)``; ``magnitude`` the proton density on the
    image grid; ``coil_maps`` ``(coil, ny * os, nx * os)``. ``venc_cm_s`` follows from the played
    first moments as the gradients are written. Of a patient that moves all truth is of the patient at rest, along the
    axes and at the places of the maps. ``encodings`` names the k-space entries, the reference first. ``noise_std`` float64
    ``(phase, encoding, ny)`` is the noise level of each line, as ``Played.noise_std``: what
    ``noise_seed`` draws from, and given without a seed too. ``spread_cm_s`` ``(phase, ny, nx)`` is the truth of a
    ``turbulence``: the root mean square over the lumen of the velocity spread along one axis; else None.

    Of a volume (``phase_contrast_volume``) every image has a partition axis before ``ny``, as have
    the lines of ``noise_std``; ``volume_flow_ml_s`` float64 ``(phase, vessel, nz)`` is the blood that crosses the
    middle of each partition along +z, for the vessels of ``record["velocity_field"]["vessels"]``. Where walls move
    (``vessel_wall``), ``vessel_mask``, ``blood_fraction`` and ``magnitude`` have a phase axis in front and all truth is
    that of the lumen of the phase; ``coil_maps`` are ``(coil, layer, ny * os, nx * os)``, and
    ``sampling`` ``(phase, encoding, nz, ny)`` bool are the lines read: the others are 0. With ``views``,
    ``readouts`` int64 ``(phase, nz, ny)`` numbers the readouts of the scan: phases that have the same one share its
    noise, as noise that is added later must; -1 is a line not read."""

    kspace: Any
    velocity_cm_s: Any
    vessel_mask: Any
    blood_fraction: Any
    magnitude: Any
    coil_maps: Any
    venc_cm_s: float
    encodings: tuple[str, ...]
    axes: tuple[str, ...]
    record: dict
    simulated: bool = True
    noise_std: Any = None
    sampling: Any = None
    spread_cm_s: Any = None
    volume_flow_ml_s: Any = None
    readouts: Any = None


def _truth(maps: Any, velocity: Any, axes: tuple[str, ...]) -> tuple[Any, Any, Any]:
    """``(velocity (phase, axis, ny, nx), lumen share, mean pd)``."""
    from torch.nn import functional as F

    lumen = (velocity != 0).any(dim=0).any(dim=0) | (maps.labels == maps.label_names.index("blood"))
    return pooled_truth(maps.pd, lumen, velocity, axes, lambda t: F.avg_pool2d(t, maps.oversample))


def pooled_truth(
    pd: Any, lumen: Any, velocity: Any, axes: tuple[str, ...], pool: Any
) -> tuple[Any, Any, Any]:
    """``(velocity (phase, axis, ...), lumen share, mean pd)`` on the voxels that ``pool`` averages
    ``(n, channel, ...)`` cells to: the velocity is the mean over the lumen of a voxel."""
    import torch

    weight = torch.where(lumen, pd, torch.zeros_like(pd))
    total = pool(weight[None, None])[0, 0]
    chosen = velocity[:, ["xyz".index(a) for a in axes]]
    mean = pool(chosen * weight) / torch.where(total > 0, total, torch.ones_like(total))
    share = pool(lumen[None, None].float())[0, 0]
    return mean, share, pool(pd[None, None])[0, 0]


def pooled_spread(pd: Any, lumen: Any, flows: Any, pool: Any) -> Any:
    """``PhaseContrast.spread_cm_s`` of ``flows`` ``(VolumeFlow, frame)``, as :func:`pooled_truth`; None without a
    spread."""
    import torch

    if any(flow is None or flow.spread is None for flow, _ in flows):
        return None
    weight = torch.where(lumen, pd, torch.zeros_like(pd))
    square = pd.new_zeros((len(flows), 1, pd.numel()))
    for row, (flow, frame) in zip(square, flows, strict=True):
        row[0, flow.cells] = flow.spread_cm_s(frame).to(pd.dtype) ** 2
    total = pool(weight[None, None])
    mean = pool(square.view(-1, 1, *pd.shape) * weight)
    return (mean / torch.where(total > 0, total, torch.ones_like(total)))[:, 0].sqrt()


def pooled_walls(
    pd: Any, lumen: Any, flows: Any, axes: tuple[str, ...], pool: Any
) -> tuple[Any, Any, Any, Any]:
    """The truth of ``flows`` ``(VolumeFlow, frame)`` of one stack whose walls move, on the voxels of :func:`pooled_truth`:
    ``(velocity, share, pd, spread)``, each with a phase axis in front. Every cell counts with the share of
    blood that the scan gives it; ``lumen`` are the cells of the drawn one."""
    import torch

    frames, taken = [frame for _, frame in flows], flows[0][0].taken()
    cells, count = taken.cells, len(flows)
    blood = taken.wall.share(taken.vessel, frames).to(pd.dtype)
    share = lumen.to(pd.dtype).flatten().repeat(count, 1)
    share[:, cells] = blood
    full = pd.flatten().clone()
    full[cells] = full[taken.wall.source]
    fold = lambda t: pool(t.reshape(count, -1, *pd.shape))  # noqa: E731
    weight = share * full
    total = fold(weight)
    each = torch.where(total > 0, total, torch.ones_like(total))
    velocity, square = pd.new_zeros((count, 3, pd.numel())), pd.new_zeros((count, 1, pd.numel()))
    for i, (flow, frame) in enumerate(flows):
        for part in (flow, flow.taken()):
            velocity[i][:, part.cells] += part.velocity(frame)
            if part.spread is not None:
                square[i, 0, part.cells] += part.spread_cm_s(frame).to(pd.dtype) ** 2
    chosen = velocity[:, ["xyz".index(a) for a in axes]]
    mean = fold(chosen * weight[:, None]) / each
    spread = None
    if flows[0][0].spread is not None:
        spread = (fold(square * weight[:, None]) / each)[:, 0].sqrt()
    density = fold(weight + (1.0 - share) * pd.flatten())
    return mean, fold(share)[:, 0], density[:, 0], spread


def encoding_files(
    axes: tuple[str, ...], reference: str, sequence: dict, *, field_t: float, centre: int,
    ideal_spoiling: bool = False, **family: Any,
) -> tuple[list[Any], list[np.ndarray], list[float]]:  # fmt: skip
    """The file of every encoding, the reference first, the first moments of its readout ``centre``,
    and the ``venc`` of each axis in cm/s that they play."""
    if not axes or len(set(axes)) != len(axes) or not set(axes) <= set("xyz"):
        raise ValueError(f"axes must be distinct letters of 'xyz', got {axes!r}")
    if reference not in ("compensated", "opposite"):
        raise ValueError(f"unknown reference {reference!r}; known: ['compensated', 'opposite']")
    if reference == "opposite" and len(axes) != 1:
        raise ValueError("reference 'opposite' encodes one axis; use 'compensated' for more")
    if taken := sorted({"venc_axis", "venc_state", "venc_reference"} & set(sequence)):
        raise ValueError(f"acquire_phase_contrast sets {taken} itself")
    states = [("reference", axes[0])] + [("encoded", a) for a in axes]
    files = [
        parsed_sequence(
            "phase_contrast", venc_axis=axis, venc_state=state, venc_reference=reference,
            ideal_spoiling=ideal_spoiling, **family, **sequence,
        )
        for state, axis in states
    ]  # fmt: skip
    # venc from the played moments: pi per venc of difference to the reference.
    moments = [echo_moments(s, field_t)[0][centre] for s in files]
    played = [
        1.0 / (2.0 * abs(m - moments[0])[..., "xyz".index(a)]) * 100.0
        for m, a in zip(moments[1:], axes, strict=True)
    ]
    return files, moments, played


def acquire_phase_contrast(
    maps: Any, scanner: ScannerCondition, *, matrix: tuple[int, int], venc_cm_s: float,
    tr_ms: float, te_ms: float, flip_deg: float, noise_seed: int | None,
    axes: tuple[str, ...] = ("z",), reference: str = "compensated",
    min_amplitude: float = 1e-4, threads: int | None = None, ideal_spoiling: bool = False, **sequence: Any,
) -> PhaseContrast:  # fmt: skip
    """Scan ``maps``, whose ``flow`` is a ``VelocityField``, once per encoding. ``axes`` are distinct
    letters of ``xyz``: one gives a referenced two-point, three the four-point acquisition. With a
    ``heartbeat`` on the field every frame is scanned as one heart phase of an ideally gated cine;
    else the field's ``frame``, or its mean over the beat. ``sequence`` holds further options of the
    ``phase_contrast`` family (``dummies``, ``dwell_us``, gradient limits). ``ideal_spoiling`` takes what is
    transverse at each excitation as gone, as in ``read_pulseq``."""
    import torch
    from torch.nn import functional as F

    field = getattr(maps, "flow", None)
    if not isinstance(field, VelocityField):
        raise TypeError(f"acquire_phase_contrast: maps.flow must be a VelocityField, got {field!r}")
    axes = tuple(axes)
    ny, nx = (int(n) for n in matrix)
    cells = (ny * maps.oversample, nx * maps.oversample)
    if tuple(maps.pd.shape) != cells:
        raise ValueError(f"matrix {matrix} does not fit maps of {tuple(maps.pd.shape)} cells")
    files, moments, played = encoding_files(
        axes, reference, sequence, field_t=maps.field_t, centre=ny // 2, matrix=(ny, nx),
        fov_mm=maps.fov_mm, slice_mm=float(maps.slice_mm), tr_ms=tr_ms, te_ms=te_ms,
        flip_deg=flip_deg, venc_cm_s=venc_cm_s, ideal_spoiling=ideal_spoiling,
    )  # fmt: skip
    coils = object_coils(scanner, maps, (ny, nx), threads)
    fixed = replace(scanner, coil_maps=coils, coil_seed=None)
    if field.heartbeat is not None and not field.heartbeat.regular:
        raise ValueError(
            "acquire_phase_contrast: an ideally gated cine needs a regular beat, not beats_ms"
        )
    frames = list(range(field.frames)) if field.heartbeat is not None else [field.frame]
    still = [replace(field, heartbeat=None, frame=frame) for frame in frames]
    run = partial(play, matrix=(ny, nx), min_amplitude=min_amplitude, threads=threads)
    # One encoding plays every heart phase: only the velocities differ between them.
    shots = []
    for e, seq in enumerate(files):
        # Derived, so that scans of consecutive seeds share no noise.
        seeds = [None if noise_seed is None else _native.derive_seed(noise_seed, "phase_contrast", [p, e])
                 for p in range(len(frames))]  # fmt: skip
        shots.append(flowing_frames(run, seq, maps, fixed, still, seeds))
    kspace = torch.stack([
        torch.stack([o.signal.reshape(o.signal.shape[0], ny, nx) for o in phase])
        for phase in zip(*shots, strict=True)
    ])  # fmt: skip
    truth = [flow.at(flow.frame) for flow in still]
    levels = [out.noise_std for phase in zip(*shots, strict=True) for out in phase]
    velocity, share, pd = _truth(maps, torch.stack(truth), axes)
    own = maps.labels == maps.label_names.index("blood")
    spread = pooled_spread(
        maps.pd,
        own,
        [(f.along, f.frame) for f in still],
        lambda t: F.avg_pool2d(t, maps.oversample),
    )
    record = {
        "simulated": "SIMULATED", "venc_cm_s": played[0], "venc_reference": reference,
        "te_ms": float(te_ms), "tr_ms": float(tr_ms), "flip_deg": float(flip_deg),
        "noise_seed": noise_seed, "first_moments_cycles_s_per_m": [m.tolist() for m in moments],
        "phases": "ideal_gating" if field.heartbeat is not None else "single",
        "order": "segmented", "velocity_frame": "patient_at_rest",
        "rr_ms": None if field.heartbeat is None else field.heartbeat.rr_ms,
        "velocity_field": field.record,
    }  # fmt: skip
    if ideal_spoiling:
        record["ideal_spoiling"] = True
    return PhaseContrast(
        kspace=kspace, velocity_cm_s=velocity, vessel_mask=share >= 0.5,
        blood_fraction=share, magnitude=pd, coil_maps=coils, venc_cm_s=float(played[0]),
        encodings=("reference", *axes), axes=axes, record=record,
        noise_std=np.reshape(levels, (len(frames), len(files), ny)), spread_cm_s=spread,
    )  # fmt: skip


def reconstruct_velocity(
    scan: PhaseContrast, *, unwrap: bool = False, background_order: int | None = None,
    static: Any = None,
) -> Any:  # fmt: skip
    """``(phase, axis, ny, nx)`` cm/s from a fully sampled :class:`PhaseContrast`: centred inverse
    FFT, ``pc_velocity``; with ``unwrap`` the ``pc_unwrap`` of the cine; with ``background_order``
    the ``pc_background`` polynomial fitted on ``static`` (bool ``(ny, nx)``). Of a volume every
    image has a partition axis: each partition is unwrapped on its own, and the polynomial is that
    of ``pc_background_3d``. Lines that were not read count as 0."""
    import torch

    from spectramr_io.solvers.api import solve

    if (background_order is None) != (static is None):
        raise ValueError("give background_order and static together")
    volume = scan.kspace.ndim == 6
    dims = (-3, -2, -1) if volume else (-2, -1)
    images = torch.fft.fftshift(
        torch.fft.ifftn(torch.fft.ifftshift(scan.kspace, dim=dims), dim=dims, norm="ortho"),
        dim=dims,
    )
    if volume:  # every partition is an image of its own, (partition * phase, encoding, coil, ...)
        phases = images.shape[0]
        images = images.movedim(3, 0).flatten(0, 1).contiguous()
    venc = torch.tensor([scan.venc_cm_s], dtype=torch.float32, device=images.device)
    out = []
    for i in range(len(scan.axes)):
        pair = images[:, [0, i + 1]]
        v = solve("pc_velocity", pair, arrays={"venc": venc}, scheme="two_point")
        v = v.outputs["velocity"][:, 0]
        cines = v.split(phases) if volume else [v]
        if unwrap:
            cines = [
                solve("pc_unwrap", c.to(torch.complex64), venc=scan.venc_cm_s)
                .outputs["velocity"]
                .real
                for c in cines
            ]
        v = torch.stack(cines, dim=1) if volume else cines[0]
        if background_order is not None:
            fit = solve(
                "pc_background_3d" if volume else "pc_background", v.to(torch.complex64),
                mask=static.to(torch.float32).expand_as(v).contiguous(), order=background_order,
            )  # fmt: skip
            v = fit.outputs["corrected"].real
        out.append(v)
    return torch.stack(out, dim=1)
