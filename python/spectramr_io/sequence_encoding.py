"""What a Pulseq file encodes: the k-space of every sample as an image reconstruction reads it, and the
timing of the readout through the centre. ``played_kspace`` puts the samples of
``scanner_twin.play`` on a Cartesian grid, ``cartesian`` those of any sequence that fills it.

The nominal trajectory is used, not the played one: field errors, gradient delays and concomitant fields
then stay in the data as they do on a scanner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io._kept import Kept
from spectramr_io.pulseq import PulseqSequence, read_pulseq
from spectramr_io.sequence_pathway import pathway, pulse_times

__all__ = [
    "Encoding",
    "cartesian",
    "encode",
    "is_cartesian",
    "played_images",
    "played_kspace",
    "volume_kspace",
]

#: Grid steps a sample of a Cartesian sequence may lie off its grid point.
OFF_GRID = 0.02
#: Where the samples of an encoding lie, which every scan of its protocol asks for. Entries are by
#: the identity of the encoding: its arrays must not change after the first use.
_AT = Kept(32)


@dataclass(frozen=True)
class Encoding:
    """``k`` ``(sample, 3)`` in cycles/m in play order, and ``readout`` ``(sample,)`` the readout of each
    sample. The other values are those of the readout with the sample nearest the k-space centre:
    ``te_ms`` from the excitation to that sample, ``tr_ms`` to the next excitation, ``ti_ms`` from the
    last inversion to the excitation (0: none), ``b_value`` in s/mm^2. ``echo_train`` is the largest number of readouts after one excitation."""

    sequence: PulseqSequence = field(repr=False)
    k: np.ndarray = field(repr=False)
    readout: np.ndarray = field(repr=False)
    te_ms: float
    tr_ms: float
    ti_ms: float
    flip_deg: float
    b_value: float
    echo_train: int
    readouts: int
    #: The value of each Pulseq label of the file at every readout; 0 before its first setting.
    labels: dict[str, np.ndarray] = field(default_factory=dict, repr=False)


def encode(
    source: str | bytes, *, ideal_spoiling: bool = False, orders: Sequence[int] | None = None
) -> Encoding:
    """The encoding of the text of a ``.seq`` file; ``ideal_spoiling`` as in ``read_pulseq``. ``orders`` names
    another coherence pathway than the one that stays transverse (``sequence_pathway``), such as the
    ``STEAM_ORDERS`` of a stimulated echo."""
    data = source.encode() if isinstance(source, str) else source
    return encoding_of(read_pulseq(data, ideal_spoiling=ideal_spoiling), orders=orders)


def encoding_of(seq: PulseqSequence, *, orders: Sequence[int] | None = None) -> Encoding:
    """:func:`encode` of a sequence that is read already."""
    events = seq.timeline()
    if not events:
        raise ValueError("the sequence reads no sample")
    if orders is not None:
        ways = pathway(seq, orders)
        events = [replace(e, k=v["k"], b=v["b"]) for e, v in zip(events, ways, strict=True)]
    k = np.concatenate([e.k for e in events])
    nearest = [float(np.square(e.k).sum(1).min()) for e in events]
    # The first of the readouts that cross the centre equally closely.
    central = events[int(np.argmin(np.asarray(nearest) > min(nearest) + 1e-6))]
    sample = int(np.square(central.k).sum(1).argmin())
    shots = np.bincount([e.repetition for e in events])
    return Encoding(
        sequence=seq,
        k=k,
        readout=np.repeat(np.arange(len(events)), [len(e.k) for e in events]),
        te_ms=1e3 * float(central.sample_times_s[sample] - central.t_excitation_s),
        tr_ms=1e3 * central.tr_s,
        ti_ms=_inversion_ms(seq, 1e3 * central.t_excitation_s),
        flip_deg=central.flip_excitation_deg,
        b_value=central.b,
        echo_train=int(shots.max()),
        readouts=len(events),
        labels={
            name: np.array([e.labels.get(name, 0) for e in events])
            for name in sorted({name for e in events for name in e.labels})
        },
    )


def _inversion_ms(seq: PulseqSequence, excitation_ms: float) -> float:
    """From the last inversion (RF use ``i``) after the previous excitation to the excitation at
    ``excitation_ms``; 0 when there is none. Only 1.5 files state the use of a pulse."""
    inversion = None
    for t, use in pulse_times(seq):
        at = t * 1e3
        if use == "i":
            inversion = at
        elif use == "e":
            if abs(at - excitation_ms) < 1e-3:
                return 0.0 if inversion is None else at - inversion
            inversion = None
    return 0.0


def _nearest(k: np.ndarray, fov_mm: tuple[float, float]) -> tuple[np.ndarray, float]:
    at = k[:, :2] * np.array([fov_mm[1], fov_mm[0]]) * 1e-3
    grid = np.rint(at)
    return grid, float(np.abs(at - grid).max())


def is_cartesian(encoding: Encoding, fov_mm: tuple[float, float]) -> bool:
    """Whether every sample lies on the grid of ``fov_mm``; else it needs a gridding NUFFT."""
    worst = _AT.of(encoding, tuple(fov_mm), lambda: _nearest(encoding.k, fov_mm)[1])
    return worst <= OFF_GRID


def played_kspace(
    signal: Any, encoding: Encoding, matrix: tuple[int, int], fov_mm: tuple[float, float]
) -> tuple[Any, Any]:
    """``(kspace, sampled)`` of the ``(coil, sample)`` signal of ``play``: ``(coil, ny, nx)`` centred,
    0 where nothing was read, and the bool ``(ny, nx)`` of what was, on the signal's device.

    Raises when a sample is off the grid of ``matrix`` over ``fov_mm`` (a spiral, a radial line, a
    readout on a gradient ramp) or a grid point is read twice.
    """
    ny, nx = matrix
    key = (ny, nx, *fov_mm, str(signal.device))
    index, sampled = _AT.of(encoding, key, lambda: _placed(encoding.k, matrix, fov_mm, signal.device))
    return _put(signal, index, matrix), sampled.clone()


def _put(signal: Any, index: Any, matrix: tuple[int, int]) -> Any:
    out = signal.new_zeros((*signal.shape[:-1], matrix[0] * matrix[1]))
    out[..., index] = signal
    return out.unflatten(-1, tuple(matrix))


def played_images(
    signal: Any, encoding: Encoding, matrix: tuple[int, int], fov_mm: tuple[float, float], label: str
) -> dict[int, tuple[Any, Any]]:
    """:func:`played_kspace` of the readouts of each value of the Pulseq ``label``: the echoes (``ECO``) of a
    Dixon scan, the images (``SET``) of an MP2RAGE or a T1 map, the frames (``REP``) of a series."""
    import torch

    if label not in encoding.labels:
        raise ValueError(f"the sequence sets no label {label!r}; it sets {sorted(encoding.labels)}")
    of, out = encoding.labels[label][encoding.readout], {}
    for value in np.unique(of):
        at = np.flatnonzero(of == value)
        chosen = signal[:, torch.from_numpy(at).to(signal.device)]
        index, sampled = _placed(encoding.k[at], matrix, fov_mm, signal.device)
        out[int(value)] = _put(chosen, index, matrix), sampled
    return out


def _placed(
    k: np.ndarray, matrix: tuple[int, int], fov_mm: tuple[float, float], device: Any
) -> tuple[Any, Any]:
    """``(index, sampled)`` of :func:`played_kspace`: the flat grid point of every sample."""
    import torch

    (ny, nx), (fy, fx) = matrix, fov_mm
    grid, worst = _nearest(k, fov_mm)
    if worst > OFF_GRID:
        raise ValueError(
            f"the sequence is not Cartesian on {ny} x {nx} over {fy:g} x {fx:g} mm: a sample is "
            f"{worst:.2f} grid steps from the grid"
        )
    col, row = grid[:, 0].astype(np.int64) + nx // 2, grid[:, 1].astype(np.int64) + ny // 2
    if min(col.min(), row.min()) < 0 or col.max() >= nx or row.max() >= ny:
        raise ValueError(f"the sequence reads beyond the k-space of {ny} x {nx}")
    index = row * nx + col
    if len(np.unique(index)) != len(index):
        raise ValueError("the sequence reads a k-space point twice: averages are not supported")
    index = torch.from_numpy(index).to(device)
    sampled = torch.zeros(ny * nx, dtype=torch.bool, device=device)
    sampled[index] = True
    return index, sampled.unflatten(0, (ny, nx))


def cartesian(
    signal: Any, k: np.ndarray, matrix: tuple[int, int], fov_mm: tuple[float, float]
) -> Any:
    """``(..., ny, nx)`` centred k-space of the ``(..., sample)`` signal of a play that fills it, whatever order its lines and
    samples were played in; ``k`` as ``Played.k``. What leaves a gap, reads a point twice or lies off the grid is refused."""
    if signal.shape[-1] != len(k):
        raise ValueError(f"cartesian: {signal.shape[-1]} samples and {len(k)} places in k-space")
    index, sampled = _placed(k, matrix, fov_mm, signal.device)
    if len(k) != sampled.numel():
        raise ValueError(f"cartesian: {len(k)} samples do not fill the matrix {tuple(matrix)}")
    return _put(signal, index, matrix)


def volume_kspace(signal: Any, k: np.ndarray, matrix: tuple[int, int, int]) -> Any:
    """``(coil, nz, ny, nx)`` of the ``(coil, sample)`` signal of a fully sampled 3-D Cartesian
    acquisition read along x, whatever order its lines were played in; ``k`` as ``Played.k``."""
    import torch

    if len(k) != int(np.prod(matrix)) or signal.shape[1] != len(k):
        raise ValueError(f"{len(k)} samples do not fill the matrix {matrix}")
    order = np.lexsort(np.round(k, 3).T)  # by kz, then ky, then kx
    index = torch.from_numpy(order).to(signal.device)
    return signal[:, index].unflatten(1, tuple(matrix))
