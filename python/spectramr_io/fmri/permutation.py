"""Sign-flip test of a group mean, with family-wise p values of voxels and of clusters.

If the mean effect is zero and each subject's error is symmetric about it, every sign of every
subject is equally likely. The largest statistic of the volume under each choice of signs gives p
values that hold for the whole volume, without a model of the smoothness (Nichols and Holmes, Hum.
Brain Mapp. 15, 2002).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.spatial.mask_tools import components

__all__ = ["SignFlipTest", "sign_flip_test"]

_BATCH = 32  # sign choices evaluated together


@dataclass(frozen=True)
class SignFlipTest:
    """``t`` of the mean, the two-sided family-wise ``p_voxel`` and, where ``|t|`` exceeds the
    cluster threshold, ``p_cluster`` of the voxel's cluster (1 elsewhere; None without a threshold).
    ``choices`` counts the sign choices, the unflipped one included."""

    t: Any
    p_voxel: Any
    p_cluster: Any
    choices: int


def _signs(subjects: int, permutations: int, seed: int) -> np.ndarray:
    """Rows of +-1, the unflipped one first: all of them up to a common sign, which a two-sided test
    cannot tell apart, if they are no more than ``permutations``, else random ones."""
    if subjects - 1 < 31 and 2 ** (subjects - 1) <= permutations:
        bits = np.arange(2 ** (subjects - 1))[:, None] >> np.arange(subjects) & 1
    else:
        bits = np.random.default_rng(seed).integers(0, 2, (permutations, subjects))
        bits[0] = 0
    return 1.0 - 2.0 * bits


def _sizes(above: Any) -> tuple[Any, Any]:
    """``(label, count)`` of the clusters of ``above (B, X, Y, Z)``: the size of a voxel's cluster is
    ``count[label]``. An empty slice after every volume keeps them apart in one labelling."""
    import torch
    import torch.nn.functional as F

    b, _, *plane = above.shape
    label = components(F.pad(above, (0, 0, 0, 0, 0, 1)).reshape(-1, *plane))
    count = torch.bincount(label.flatten(), minlength=label.numel() + 1)
    count[-1] = 0  # the label of every voxel outside
    return label.reshape(b, -1, *plane)[:, :-1], count


def _cluster_size(t: Any, threshold: float) -> Any:
    """The size of the cluster each voxel of ``t (B, X, Y, Z)`` is in, the two signs apart."""
    total = 0
    for side in (t, -t):
        label, count = _sizes(side > threshold)
        total = total + count[label]
    return total


def sign_flip_test(
    effects: Any,
    *,
    mask: Any = None,
    cluster_t: float | None = None,
    permutations: int = 5000,
    seed: int = 0,
) -> SignFlipTest:
    """Test the mean of ``effects (X, Y, Z, S)`` over the subjects against zero inside ``mask``.

    ``cluster_t`` joins face neighbours with ``t`` beyond it into clusters, judged by their number
    of voxels. A family-wise p can be no smaller than ``1 / choices``. The signs come from ``seed``
    alone, so the CPU and CUDA use the same ones.
    """
    import torch

    if effects.ndim != 4 or not effects.is_floating_point() or effects.shape[-1] < 2:
        raise ValueError(
            f"effects must be real maps (X, Y, Z, S) of two or more subjects, got {tuple(effects.shape)}"
        )
    *space, n = effects.shape
    if mask is None:
        mask = torch.ones(space, dtype=torch.bool, device=effects.device)
    if mask.dtype != torch.bool or mask.shape != tuple(space) or not bool(mask.any()):
        raise ValueError(f"mask must be boolean of shape {tuple(space)} and not empty")
    if permutations < 1 or (cluster_t is not None and not cluster_t > 0):
        raise ValueError("permutations and cluster_t must be positive")
    y = effects[mask].double()
    if not bool(y.isfinite().all()):
        raise ValueError("effects are not finite inside the mask")
    signs = torch.as_tensor(_signs(n, permutations, seed), device=y.device)
    power = y.square().sum(-1)

    def statistic(some: Any) -> Any:
        mean = y @ some.T / n  # (voxels, choices); flipping leaves the sum of squares as it is
        rest = (power[:, None] - n * mean.square()).clamp(min=0)
        # Equal courses leave only rounding: no variance to test against, as in the GLM.
        safe = rest > 1e-14 * power[:, None]
        return torch.where(safe, mean / (rest / (n * (n - 1))).sqrt(), 0.0)

    def maps(t: Any) -> Any:
        out = t.new_zeros((t.shape[1], *space))
        out[:, mask] = t.T
        return out

    top, largest = [], []
    for some in signs.split(_BATCH):
        t = statistic(some)
        top.append(t.abs().amax(0))
        if cluster_t is not None:
            largest.append(_cluster_size(maps(t), cluster_t).flatten(1).amax(1))
    observed = maps(statistic(signs[:1]))[0]

    def exceeded(value: Any, null: Any) -> Any:
        """The share of ``null`` at or above ``value``; equal numbers may differ by rounding."""
        ranked = null.double().sort().values
        below = torch.searchsorted(ranked, value.double() * (1 - 1e-10))
        return (len(ranked) - below) / len(ranked)

    p_voxel = torch.where(mask, exceeded(observed.abs(), torch.cat(top)), 1.0)
    p_cluster = None
    if cluster_t is not None:
        size = _cluster_size(observed[None], cluster_t)[0]
        p_cluster = torch.where(size > 0, exceeded(size, torch.cat(largest)), 1.0)
    return SignFlipTest(observed, p_voxel, p_cluster, len(signs))
