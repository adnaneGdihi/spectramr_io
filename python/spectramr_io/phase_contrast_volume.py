"""Phase contrast of a slab with velocity encoding along any axes over the heart phases ("4-D flow"),
and its truth. SIMULATED.

:func:`acquire_volume_phase_contrast` scans a stack of layers whose blood moves
(``vessel_volume.vessel_flow``) once per encoding and heart phase with the ``phase_contrast`` family
and its partition encoding. The result is a ``phase_contrast.PhaseContrast`` with a partition axis,
which ``phase_contrast.reconstruct_velocity`` turns into velocity.

Every heart phase is a whole scan at one phase of the beat (an ideally gated cine): a scan of lines
gathered over many beats has the same lines, so a pattern in ``sampling`` stands for its speed. With
``views`` the lines come from real beats, regular or not, at the times of a retrospective scan (``gated_volume``). The
slab is excited every TR through the beat, and the history of the blood follows the beat.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io import _native, gated_volume
from spectramr_io.eddy_order import in_turn, with_carried
from spectramr_io.flow_moments import encoding_centre
from spectramr_io.phase_contrast import (
    PhaseContrast,
    encoding_files,
    pooled_spread,
    pooled_truth,
    pooled_walls,
)
from spectramr_io.volume_flow import VolumeFlow

__all__ = ["acquire_volume_phase_contrast"]


def _sampling(sampling: Any, shape: tuple[int, int, int, int]) -> np.ndarray:
    """``(phase, encoding, nz, ny)`` bool of a pattern over ky-kz for all, each phase or each scan."""
    if sampling is None:
        return np.ones(shape, dtype=bool)
    given = np.asarray(sampling.cpu() if hasattr(sampling, "cpu") else sampling)
    known = {2: given[None, None], 3: given[:, None], 4: given} if given.ndim in (2, 3, 4) else {}
    full = known.get(given.ndim)
    fits = full is not None and all(
        n in (1, m) for n, m in zip(full.shape[:2], shape, strict=False)
    )
    if given.dtype != bool or not fits or full.shape[2:] != shape[2:]:
        raise ValueError(
            f"sampling must be bool (nz, ny), (phase, nz, ny) or (phase, encoding, nz, ny) of {shape},"
            f" got {given.dtype} {given.shape}"
        )
    full = np.broadcast_to(full, shape)
    if not full.any(axis=(2, 3)).all():
        raise ValueError("sampling reads no line of a scan")
    return full


def acquire_volume_phase_contrast(
    layers: Sequence[Any], scanner: Any, *, flow: VolumeFlow, matrix: tuple[int, int, int],
    slab_mm: float, venc_cm_s: float, tr_ms: float, te_ms: float, flip_deg: float,
    noise_seed: int | None, axes: tuple[str, ...] = ("x", "y", "z"),
    reference: str = "compensated", sampling: Any = None, views: int | None = None, order: str = "segmented",
    method: str = "closed",
    ideal_spoiling: bool = True, min_amplitude: float = 1e-4, threads: int | None = None,
    **sequence: Any,
) -> PhaseContrast:  # fmt: skip
    """Scan ``layers`` with ``flow`` for an image of ``matrix`` ``(nz, ny, nx)`` over ``slab_mm``.

    The options are those of ``acquire_phase_contrast``. With a ``heartbeat`` on ``flow`` and no
    ``frame`` every frame is a heart phase; else one phase is scanned. ``sampling`` picks the lines,
    bool ``(nz, ny)``, with a phase or a phase and an encoding axis in front; a line has the samples
    and the noise it has in the full scan. ``views`` scans over real beats, ``views`` lines with all their encodings
    again and again in each; ``beats_ms`` needs it. ``order`` of the encodings without ``views`` is ``segmented``, one whole
    scan after the other, or ``interleaved``, all encodings of a line in turn as ``views`` always has them: it is
    where the eddy currents of a line come from. ``method`` is ``closed`` (``scan_volume``; with
    ``ideal_spoiling``, as a short TR needs) or ``played`` (``play_volume``, minutes to hours, which reads
    ``min_amplitude``). ``sequence`` holds further options of the ``phase_contrast`` family."""
    import torch
    from torch.nn import functional as F

    from spectramr_io.scanner_at_rest import Encodings
    from spectramr_io.scanner_closed import noisy, scan_flows
    from spectramr_io.scanner_twin import _convert
    from spectramr_io.scanner_volume import _coils, play_flows

    if not isinstance(flow, VolumeFlow):
        raise TypeError(f"acquire_volume_phase_contrast: flow must be a VolumeFlow, got {flow!r}")
    if method not in ("closed", "played"):
        raise ValueError(f"unknown method {method!r}; known: ['closed', 'played']")
    if order not in ("segmented", "interleaved"):
        raise ValueError(f"unknown order {order!r}; known: ['interleaved', 'segmented']")
    turns = views is not None or order == "interleaved"
    eddy = scanner.errors is not None and any(a for a, _ in scanner.errors.eddy)
    if eddy and turns and method == "played":
        raise ValueError(
            "acquire_volume_phase_contrast: method 'played' has the eddy currents of encodings one after "
            "the other; use method 'closed' with views or order 'interleaved'"
        )
    if "partitions" in sequence:
        raise ValueError("acquire_volume_phase_contrast sets partitions itself, from matrix")
    layers, axes = list(getattr(layers, "layers", ()) or layers), tuple(axes)
    nz, ny, nx = matrix = tuple(int(n) for n in matrix)
    first = layers[0]
    if first.pd.shape != (ny * first.oversample, nx * first.oversample):
        raise ValueError(f"matrix {matrix} does not fit maps of {tuple(first.pd.shape)} cells")
    files, moments, venc = encoding_files(
        axes, reference, sequence, field_t=first.field_t, centre=nz // 2 * ny + ny // 2,
        matrix=(ny, nx), fov_mm=first.fov_mm, slice_mm=float(slab_mm), partitions=nz, tr_ms=tr_ms,
        te_ms=te_ms, flip_deg=flip_deg, venc_cm_s=venc_cm_s,
    )  # fmt: skip
    # Blood that slows down, as behind a narrow valve, then has the phase of its velocity there.
    flow = replace(flow, placed_s=encoding_centre(files[0], files[1], float(first.field_t), nz // 2 * ny + ny // 2))
    gated = flow.heartbeat is not None and flow.frame is None
    if gated and views is None and not flow.heartbeat.regular:
        raise ValueError(
            "acquire_volume_phase_contrast: an ideally gated cine needs a regular beat; beats_ms needs views"
        )
    read = _sampling(sampling, (flow.frames if gated else 1, len(files), nz, ny))
    if views is not None:
        plan = gated_volume.plan(flow, read, views, float(tr_ms) * 1e-3)
        truth = plan.truth(flow)
        truths = [(truth, p) for p in range(flow.frames)]
        clocks = [plan.clocks(e) for e in range(len(files))]
    else:
        flows = [replace(flow, frame=f) for f in range(flow.frames)] if gated else [flow]
        plan, truths = None, [(f, f.frame) for f in flows]
    coils = _coils(scanner, first, (len(layers), *first.pd.shape), (ny, nx), threads)
    exact = replace(scanner, coil_maps=coils, coil_seed=None, digitiser=None)
    scan = {"matrix": matrix, "slab_mm": slab_mm, "threads": threads}
    if method == "closed":
        run, scan["ideal_spoiling"] = scan_flows, ideal_spoiling
    else:
        run, scan["min_amplitude"] = play_flows, min_amplitude
    kspace = torch.zeros(
        (len(read), len(files), len(coils), nz, ny, nx),
        dtype=torch.complex64,
        device=first.pd.device,
    )
    levels = np.zeros((len(read), len(files), nz, ny))
    kept = torch.as_tensor(read.copy(), device=kspace.device)
    per_file = [np.flatnonzero(read[:, e].any(axis=0)) for e in range(len(files))]
    takens = [None if len(lines) == nz * ny else lines for lines in per_file]
    if method == "closed":
        scan["encodings"] = Encodings(files, takens)
    carried = None
    if eddy and turns:
        carried = plan.carried(files, exact.errors) if plan else in_turn(files, exact.errors, None)
    for e, (seq, lines, taken) in enumerate(zip(files, per_file, takens, strict=True)):
        if plan is not None:
            flows = [flow.at_clock(clock) for clock in clocks[e]]
        # Over real beats each phase has eddy currents of its own, in the tissue too.
        each = [(exact, flows)] if carried is None or plan is None else [(exact, [f]) for f in flows]
        if carried is not None:
            lags = [carried[e]] if plan is None else carried[e]
            each = [
                (replace(exact, errors=with_carried(exact.errors, lag)), some)
                for (_, some), lag in zip(each, lags, strict=True)
            ]
        shots = [
            shot for one, some in each
            for shot in run(seq, layers, one, some, [None] * len(some), lines=taken, **scan)
        ]  # fmt: skip
        at = torch.as_tensor(lines, device=kspace.device)
        noise = None
        if plan is not None and noise_seed is not None:
            noise = kspace.new_zeros((len(read), len(coils), nz * ny, nx))
            for p, one in enumerate(noise):  # the kernel may write in place
                seed = _native.derive_seed(noise_seed, "phase_contrast_volume", [p, e])
                level = float(shots[p].noise_std[0])
                noise[p] = noisy(one.flatten(1), level, seed, threads).view_as(one)
            plan.share_noise(noise)
        for p, shot in enumerate(shots):
            level = float(shot.noise_std[0])
            full = kspace.new_zeros((len(coils), nz * ny, nx))
            full[:, at] = shot.signal.unflatten(1, (-1, nx))
            full = full.flatten(1)
            if noise is not None:
                full = full + noise[p].flatten(1)
            elif noise_seed is not None:
                # Derived, so that scans of consecutive seeds share no noise.
                seed = _native.derive_seed(noise_seed, "phase_contrast_volume", [p, e])
                full = noisy(full, level, seed, threads)
            whole = replace(
                shot, signal=full, samples=[nx] * (nz * ny), noise_std=np.full(nz * ny, level)
            )
            full = _convert(whole, scanner).signal.unflatten(1, (nz, ny, nx))
            kspace[p, e] = full * kept[p, e, :, :, None]
            levels[p, e] = level
    velocity = torch.stack([f.on_grid(p) for f, p in truths])
    pd = torch.stack([m.pd for m in layers])
    lumen = torch.stack([m.labels == m.label_names.index("blood") for m in layers])
    lumen |= (velocity != 0).any(dim=0).any(dim=0)
    size = (len(layers) // nz, first.oversample, first.oversample)
    pool = lambda t: F.avg_pool3d(t, size)  # noqa: E731
    if flow.wall is None:
        spread = pooled_spread(pd, lumen, truths, pool)
        velocity, share, pd = pooled_truth(pd, lumen, velocity, axes, pool)
    else:
        velocity, share, pd, spread = pooled_walls(pd, lumen, truths, axes, pool)
    cell_cm2 = first.fov_mm[0] * first.fov_mm[1] / first.pd.numel() * 1e-2
    through = torch.stack([f.through_cm_s(p) for f, p in truths]) * cell_cm2
    through = through.unflatten(2, (nz, -1)).mean(3)
    record = {
        "simulated": "SIMULATED", "venc_cm_s": venc[0], "venc_reference": reference,
        "te_ms": float(te_ms), "tr_ms": float(tr_ms), "flip_deg": float(flip_deg),
        "noise_seed": noise_seed, "first_moments_cycles_s_per_m": [m.tolist() for m in moments],
        "phases": "retrospective" if plan else "ideal_gating" if gated else "single",
        "views": views, "order": "interleaved" if turns else "segmented",
        "velocity_frame": "patient_at_rest", "velocity_at_s": flow.placed_s, "scan_s": plan and float(plan.times.max()) + len(files) * plan.step_s,
        "rr_ms": None if flow.heartbeat is None else flow.heartbeat.rr_ms,
        "velocity_field": flow.record, "slab_mm": float(slab_mm), "method": method,
        "ideal_spoiling": ideal_spoiling if method == "closed" else None,
        "sampled_share": float(read.mean()),
    }  # fmt: skip
    return PhaseContrast(
        kspace=kspace, velocity_cm_s=velocity, vessel_mask=share >= 0.5, blood_fraction=share,
        magnitude=pd, coil_maps=coils, venc_cm_s=float(venc[0]), encodings=("reference", *axes),
        axes=axes, record=record, noise_std=levels, sampling=kept,
        spread_cm_s=spread, volume_flow_ml_s=through,
        readouts=plan and plan.numbers(kspace.device).unflatten(1, (nz, ny)),
    )  # fmt: skip
