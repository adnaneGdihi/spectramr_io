r"""A velocity per cell in a scan of one slice: velocity phase and inflow. SIMULATED.

``VelocityField`` in ``TissueMaps.flow`` gives every cell its own velocity (``vessel_flow`` draws one
for the vessels of a patient). ``scanner_twin.play`` then adds, to the object at rest, the change of
the moving cells: a cell that is at ``r`` at the excitation carries ``exp(-2 pi i v(r) . M1)`` in every
sample, with ``M1`` the first moment of the played gradients about the excitation
(``flow_moments.echo_moments`` and ``readout_gains``). ``M1`` differs between readouts (the phase-encode
blip) and grows along a readout, which displaces blood by its velocity times the echo time. So the coil
maps of the moving cells are weighted at a few values of ``M1`` and the samples are combined by polynomial
interpolation in ``M1``, to 1e-6. The weights act as more coils: one play of the moving cells serves
many, and every frame of a cine.

Blood that has left the field of view along the readout gives no signal (``flow_edge``).

Not modelled: the motion of the vessel walls, acceleration, and what earlier repetitions
leave on moving transverse magnetisation. Blood is not carried from one cell to the next between
excitations.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io.blood_flow import inflow_ratio
from spectramr_io.flow_edge import edges, split
from spectramr_io.flow_moments import _balanced, _turns, echo_moments, readout_gains
from spectramr_io.flow_pose import carried, poses_of
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.turbulence import spread_loss
from spectramr_io.volume_flow import Instant, VolumeFlow, instants

__all__ = [
    "VelocityField", "flowing_field", "moment_nodes", "sample_weights", "with_changes",
]  # fmt: skip

#: Most nodes along one axis, and most plays of the moving cells that one velocity state may take.
_MOST, _PLAYS = 256, 1024
#: Coil maps of so many factors go through the engine in one play.
_SETS = 32
#: Standard deviations of a spread velocity that count as its band.
_TAIL = 6.0
#: Bound of the interpolation error of the phase factor.
_TOL = 1e-6


@dataclass(frozen=True, eq=False)
class VelocityField:
    """``velocity_cm_s`` float32 ``(3, h, w)`` or ``(T, 3, h, w)``, cm/s along x, y and z on the
    object grid; ``T`` frames spread evenly over a beat. With ``heartbeat`` each readout takes the
    frame its excitation falls in; else ``frame``, or with ``frame=None`` the mean over the beat.
    ``inflow`` adds the time-of-flight enhancement of the through-plane speed to a gradient echo.
    ``along``, a ``volume_flow.VolumeFlow`` of one layer, gives for its cells the way their blood has
    come in the slice instead, and so the pulses it has seen."""

    velocity_cm_s: Any
    heartbeat: Heartbeat | None = None
    frame: int | None = None
    velocity_phase: bool = True
    inflow: bool = True
    record: dict = field(default_factory=dict)
    along: VolumeFlow | None = None

    def __post_init__(self) -> None:
        import torch

        v = self.velocity_cm_s
        if not isinstance(v, torch.Tensor) or v.dtype != torch.float32 or v.ndim not in (3, 4):
            raise TypeError("velocity_cm_s must be float32 (3, h, w) or (T, 3, h, w)")
        if v.ndim == 3:
            object.__setattr__(self, "velocity_cm_s", v[None])
        v = self.velocity_cm_s
        if v.shape[1] != 3 or not bool(torch.isfinite(v).all()):
            raise ValueError(f"velocity_cm_s needs three finite components, got {tuple(v.shape)}")
        if self.frame is not None and not 0 <= self.frame < v.shape[0]:
            raise ValueError(f"frame must be in [0, {v.shape[0]}), got {self.frame}")
        if self.frame is not None and self.heartbeat is not None:
            raise ValueError("give frame or heartbeat, not both")
        if self.along is not None:
            here = ((1, *v.shape[2:]), v.shape[0], v.device)
            if (self.along.shape, self.along.frames, self.along.cells.device) != here:
                raise ValueError(f"along must be a VolumeFlow of (shape, frames, device) {here}")

    @property
    def frames(self) -> int:
        return int(self.velocity_cm_s.shape[0])

    def at(self, frame: int | Instant | None) -> Any:
        """``(3, h, w)`` cm/s of ``frame``; None: the mean over the beat."""
        if isinstance(frame, Instant):
            return self.velocity_cm_s[frame.frame] * frame.pace
        return self.velocity_cm_s.mean(0) if frame is None else self.velocity_cm_s[frame]


def _lagrange(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """``(len(x), len(nodes))`` Lagrange basis values."""
    out = np.ones((len(x), len(nodes)))
    for p, q in itertools.permutations(range(len(nodes)), 2):
        out[:, p] *= (x - nodes[q]) / (nodes[p] - nodes[q])
    return out


def moment_nodes(moments: np.ndarray, vmax_m_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(nodes (P, 3), weights (readout, P))`` with ``exp(-2 pi i v . M_j)`` equal to
    ``sum_p weights[j, p] exp(-2 pi i v . nodes[p])`` for ``|v| <= vmax_m_s`` per axis."""
    nodes, weights = [], []
    for axis in range(3):
        m, back = np.unique(moments[:, axis], return_inverse=True)
        centre, half = (m.max() + m.min()) / 2, (m.max() - m.min()) / 2
        a = 2 * math.pi * float(vmax_m_s[axis]) * half
        if a < _TOL:
            nodes.append(np.array([centre]))
            weights.append(np.ones((len(back), 1)))
            continue
        count, bound = 1, a
        while bound > _TOL and count < _MOST:
            count += 1
            bound *= a / 2 / count
        distinct = np.unique(np.round(m, 12))
        cheb = centre + half * np.cos(math.pi * (np.arange(count) + 0.5) / count)
        chosen = distinct if len(distinct) <= count else cheb
        nodes.append(chosen)
        weights.append(_lagrange(m, chosen)[back])
    total = math.prod(len(n) for n in nodes)
    if total > _PLAYS:
        raise ValueError(
            f"velocity field: the first moments spread too far for {total} > {_PLAYS} plays; "
            "lower the velocity, the matrix or the echo time"
        )
    grid = np.array(list(itertools.product(*nodes)))
    w = weights[0][:, :, None, None] * weights[1][:, None, :, None] * weights[2][:, None, None, :]
    return grid, w.reshape(len(moments), -1)


def sample_weights(
    moments: np.ndarray, gains: Sequence[np.ndarray], chosen: np.ndarray, vmax_m_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(taken, nodes, weights)`` of :func:`moment_nodes` for the readouts ``chosen``, with the first
    moment of every sample: ``moments`` ``(readout, 3)`` at the middle one plus ``gains``. ``taken`` is
    bool over all samples and ``weights`` has a row for each it takes; where no axis with moving blood
    gains a moment, ``taken`` is ``chosen`` with a row for each readout."""
    gain = np.concatenate([gains[i] for i in chosen])
    axes = _turns(gain, vmax_m_s)
    if not axes.any():
        return chosen, *moment_nodes(moments[chosen], vmax_m_s)
    sizes = np.array([len(g) for g in gains])
    inside = np.zeros(len(gains), dtype=bool)
    inside[chosen] = True
    # ``chosen`` ascends, so its samples lie in the order of the whole.
    of_all = np.repeat(moments[chosen], sizes[chosen], axis=0) + np.where(axes, gain, 0.0)
    return np.repeat(inside, sizes), *moment_nodes(of_all, vmax_m_s)


def _inflow(seq: Any, maps: Any, v_z: Any, moving: Any, b1: Any, pulses: list, events: list) -> Any:
    """Signal of the moving cells over that at rest, ``(h, w)`` float64; 1 where nothing moves."""
    import torch

    out = torch.ones_like(maps.pd, dtype=torch.float64)
    many = sum(p["excitation"] for p in pulses) > 1
    if not many or any(p["refocusing"] for p in pulses) or not all(p["excitation"] for p in pulses):
        return out

    weight = moving.double()
    scale = b1 if isinstance(b1, torch.Tensor) else torch.full_like(maps.pd, float(b1))
    sums = [(t.double() * weight).sum() for t in (maps.t1_ms, maps.t2_ms, scale)]
    t1, t2, flip, cells = torch.stack([*sums, weight.sum()]).tolist()
    ratio = inflow_ratio(
        v_z[moving].double().cpu().numpy() * 1e-2,
        thickness_m=float(maps.slice_mm) * 1e-3, tr_s=events[0].tr_s,
        flip_rad=math.radians(events[0].flip_excitation_deg * flip / cells),
        t1_s=t1 / cells * 1e-3, t2_s=t2 / cells * 1e-3,
        balanced=_balanced(seq, maps.field_t, float(maps.slice_mm)),
    )  # fmt: skip
    out[moving] = torch.as_tensor(ratio, device=out.device)
    return out


def _inflow_along(
    along: VolumeFlow | None, frame: int | Instant | None, ratio: Any, seq: Any, maps: Any, b1: Any,
    pulses: list, events: list,
) -> Any:  # fmt: skip
    """``ratio`` with the enhancement of the cells of ``along`` by the way of their blood; a spin echo
    and a prepared scan have none, as in ``_inflow``."""
    import torch

    if along is None or len(pulses) < 2:
        return ratio
    if any(p["refocusing"] for p in pulses) or not all(p["excitation"] for p in pulses):
        return ratio
    if _balanced(seq, maps.field_t, float(maps.slice_mm)):
        raise ValueError(
            "velocity field: the inflow along a path in the slice is that of a spoiled gradient echo; "
            "a balanced sequence needs inflow=False or vessels drawn as discs"
        )
    scale = b1 if isinstance(b1, torch.Tensor) else torch.full_like(maps.pd, float(b1))
    out, cells = ratio.clone(), along.cells
    out.view(-1)[cells] = along.enhancement(
        frame, tr_s=float(events[0].tr_s),
        flip_rad=torch.deg2rad(
            events[0].flip_excitation_deg * scale.expand_as(maps.pd).flatten()[cells].double()
        ),
        t1_s=maps.t1_ms.flatten()[cells].double() * 1e-3,
    )  # fmt: skip
    return out


def flowing_field(
    run: Callable[..., Any], seq: Any, maps: Any, scanner: Any, noise_seed: int | None, name: str
) -> Any:
    """``play`` of ``maps`` whose ``flow`` is a :class:`VelocityField` (see the module)."""
    if name != "signal":
        raise ValueError("scan: a VelocityField is served by play()")
    return flowing_frames(run, seq, maps, scanner, [maps.flow], [noise_seed])[0]


def _factors(
    flow: VelocityField,
    seq: Any,
    maps: Any,
    b1: Any,
    moving: Any,
    moments: Any,
    pulses: Any,
    poses: Any = None,
    errors: Any = None,
) -> Iterator[tuple[np.ndarray, Any, np.ndarray]]:
    """For each frame of ``flow`` that some readout falls in: those readouts or their samples
    (``sample_weights``), the factors ``(P, h, w)`` complex64 on the coil maps, and the weight
    ``(readout or sample, P)`` of each factor."""
    import torch

    from spectramr_io.vessel_flow import _positions

    events, gains = seq.timeline(), readout_gains(seq, maps.field_t, errors)
    if poses is not None:
        moments, gains = poses.turned(moments, gains, np.arange(len(events)))
    if not flow.velocity_phase:
        moments, gains = np.zeros_like(moments), [0 * g for g in gains]
    if flow.heartbeat is None:
        frames = [(flow.frame, np.arange(len(events)))]
    else:
        times = np.asarray([e.t_excitation_s for e in events])
        found, index = instants(times, flow.heartbeat, flow.frames, events[0].tr_s)
        frames = [(f, np.flatnonzero(index == i)) for i, f in enumerate(found)]
    still = flow.along is None or flow.along.spread is None
    of, every = edges(seq, maps.field_t), np.arange(len(events))
    y, x = _positions(maps)
    where = torch.stack([x.flatten(), y.flatten(), torch.zeros_like(x).flatten()]) * 1e-3
    for frame, chosen in frames:
        now = flow.at(frame)
        ratio = torch.ones_like(maps.pd, dtype=torch.float64)
        if flow.inflow:
            ratio = _inflow(seq, maps, now[2].abs(), moving, b1, pulses, events)
            ratio = _inflow_along(flow.along, frame, ratio, seq, maps, b1, pulses, events)
        speed = now.double() * 1e-2
        vmax, wide = speed.abs().amax(dim=(1, 2)).cpu().numpy(), None
        if not still:
            wide = torch.zeros_like(ratio)
            wide.view(-1)[flow.along.cells] = flow.along.spread_cm_s(frame) * 1e-2
            vmax = vmax + _TAIL * float(wide.max())
        place = where, speed.flatten(1) * flow.velocity_phase
        if poses is None:
            apart = split(of, every, chosen, *place)
        else:
            apart = split(of, every, chosen, *poses.placed(*place), poses.of[chosen])
        for some, lost in apart:
            here = torch.where(lost.view_as(ratio), 0.0, ratio)
            taken, nodes, weights = sample_weights(moments, gains, some, vmax)
            turns = [
                torch.tensordot(torch.as_tensor(n, device=speed.device), speed, dims=1)
                for n in nodes
            ]
            left = [here if still else here * spread_loss(wide, n) for n in nodes]
            cells = [
                torch.polar(a, -2 * math.pi * t).to(torch.complex64)
                for a, t in zip(left, turns, strict=True)
            ]
            yield taken, torch.stack(cells), weights


def flowing_frames(
    run: Callable[..., Any], seq: Any, maps: Any, scanner: Any, flows: Sequence[VelocityField],
    noise_seeds: Sequence[int | None],
) -> list[Any]:  # fmt: skip
    """One ``play`` of ``maps`` for each of ``flows``, which differ in their frames and share one
    ``velocity_cm_s``, with its own noise. The object at rest is played once, and the moving cells
    once with the coil maps of every factor side by side: neither depends on the frame."""
    import torch

    from spectramr_io.scanner_twin import object_coils

    flow, keywords = flows[0], getattr(run, "keywords", {})
    if "matrix" not in keywords:
        raise ValueError("scan: a VelocityField is served by play()")
    errors = scanner.errors
    if errors is not None:
        bend = errors.gradient_nonlinearity
        if bend is not None and not bend.linear():
            raise ValueError("play: a VelocityField with gradient nonlinearity is not modelled")
    v = flow.velocity_cm_s
    if any(f.velocity_cm_s is not v for f in flows):
        raise ValueError("flowing_frames: the flows must share one velocity_cm_s")
    if v.shape[-2:] != maps.pd.shape or v.device != maps.pd.device:
        raise ValueError(
            f"velocity_cm_s must be (T, 3, {tuple(maps.pd.shape)}) on {maps.pd.device}"
        )
    exact, threads = replace(scanner, digitiser=None), keywords.get("threads")
    still = run(seq, replace(maps, flow=None), exact, noise_seed=None)
    moving = (v != 0).any(dim=0).any(dim=0)
    if flow.along is not None and flow.along.spread is not None:
        moving.view(-1)[flow.along.cells] = True
    parts: list[list] = [[] for _ in flows]
    if bool(moving.any()):
        moments, pulses = echo_moments(seq, maps.field_t, errors)
        poses = poses_of(scanner, seq, maps.field_t)
        parts = [
            list(_factors(f, seq, maps, scanner.b1_scale, moving, moments, pulses, poses, errors))
            if f.velocity_phase or f.inflow else []
            for f in flows
        ]  # fmt: skip
    matrix = keywords["matrix"]
    if any(parts):
        coils = object_coils(scanner, maps, (int(matrix[0]), int(matrix[1])), threads)
    else:
        coils = None
    blood = replace(maps, pd=torch.where(moving, maps.pd, torch.zeros_like(maps.pd)), flow=None)
    given = [(blood, parts, 1.0)]
    return with_changes(run, seq, given, still, exact, coils, noise_seeds, scanner, threads)


def with_changes(
    run: Callable[..., Any], seq: Any, moving: Sequence[tuple[Any, Sequence[Sequence[tuple]], float]],
    still: Any, exact: Any, coils: Any, noise_seeds: Sequence[int | None], scanner: Any,
    threads: int | None,
) -> list[Any]:  # fmt: skip
    """``still``, the noise-free play of an object at rest, with the change of its moving cells and
    its own noise for each flow. ``moving`` is ``(blood, parts, base)``: moving cells alone, of which the
    object at rest holds ``base``, and for each flow and state of it ``(readouts or samples, factors on the
    coil maps, weight of each factor in each of them)``, as ``sample_weights`` gives them."""
    import torch

    from spectramr_io import dispatch
    from spectramr_io.scanner_twin import _convert, _sample_noise, _seed

    level = torch.from_numpy(_sample_noise(still).astype(np.float32)).to(still.signal.device)
    changes = [
        _changes(run, seq, blood, still, exact, coils, parts, base) for blood, parts, base in moving
    ]
    out = []
    for *change, seed in zip(*changes, noise_seeds, strict=True):
        signal = still.signal.clone()
        if seed is not None:
            signal = dispatch.op(
                "scanner_twin:noise", signal, level, seed=_seed("noise_seed", seed), threads=threads
            )
        for one in change:
            signal = signal if one is None else signal + one
        out.append(_convert(replace(still, signal=signal), scanner))
    return out


def _changes(
    run: Callable[..., Any], seq: Any, blood: Any, still: Any, exact: Any, coils: Any,
    parts: Sequence[Sequence[tuple]], share: float,
) -> Iterator[Any]:  # fmt: skip
    """For each of ``parts`` what the cells of ``blood`` add to ``still``, None where nothing moves."""
    import torch

    factors = [c for part in parts for _, cells, _ in part for c in cells]
    if factors:
        sets = _played(run, seq, blood, exact, coils, [torch.ones_like(factors[0]), *factors])
        base = next(sets)
        samples = torch.as_tensor(still.samples, device=base.device)

        # The weight of a readout, repeated over its samples.
        def each(w: np.ndarray) -> Any:
            w = torch.as_tensor(w, device=base.device)
            w = torch.repeat_interleave(w, samples) if len(w) == len(samples) else w
            return w.to(base.real.dtype)[None]

    for part in parts:
        change = torch.zeros_like(still.signal) if part else None
        for chosen, cells, weights in part:
            size = len(chosen) if chosen.dtype == bool else len(still.samples)
            for _, column in zip(cells, weights.T, strict=True):
                factor = np.zeros(size)
                factor[chosen] = column
                change += each(factor) * next(sets)
            inside = np.zeros(size)
            inside[chosen] = share
            change -= each(inside) * base
        yield change


def _played(
    run: Callable[..., Any], seq: Any, maps: Any, scanner: Any, coils: Any, factors: list
) -> Iterator[Any]:
    """The noise-free samples of ``maps`` for ``coils`` times each of ``factors``, many to a play."""
    import torch

    for i in range(0, len(factors), _SETS):
        some = factors[i : i + _SETS]
        if scanner.errors is not None and "motion" in scanner.errors.beyond_scan():
            given = carried(scanner, coils, torch.stack(some))
        else:
            stack = torch.cat([coils * f for f in some])
            given = replace(scanner, coil_maps=stack, coil_seed=None, n_coils=len(stack))
        yield from run(seq, maps, given, noise_seed=None).signal.split(len(coils))
