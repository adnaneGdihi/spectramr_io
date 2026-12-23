"""The graph of ``storm``: which frames of a series look alike, from their navigators."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def graph_laplacian(
    navigators: torch.Tensor, *, sigma: float | None = None, neighbours: int | None = None
) -> torch.Tensor:
    """``D - W`` (unnormalised) of ``(E, E)`` complex64, ``W_ij = exp(-||n_i - n_j||^2 / sigma^2)``.

    ``navigators`` holds one signal per frame, ``(E, ...)``, such as the centre of k-space that every
    frame samples (``kspace[..., 14:18, 10:14]``). ``sigma`` defaults to the median distance between
    two frames. ``neighbours`` keeps, for each frame, the edges to that many nearest frames, and an
    edge that either end keeps stays; without it every pair is joined.

    Pass the result as ``solve("storm", ..., arrays={"laplacian": graph_laplacian(n)})``.
    """
    import torch

    n = navigators.flatten(1)
    e = n.shape[0]
    if navigators.dim() < 2 or e < 2:
        raise ValueError(f"navigators must be (E, ...) with E >= 2, got {tuple(navigators.shape)}")
    if not torch.isfinite(n).all():
        raise ValueError("navigators hold a NaN or an infinity")
    if sigma is not None and not sigma > 0:
        raise ValueError(f"sigma must be above 0, got {sigma}")
    if neighbours is not None and not 1 <= neighbours < e:
        raise ValueError(f"neighbours must be in 1 to {e - 1}, got {neighbours}")
    n = torch.view_as_real(n.to(torch.complex128)).flatten(1)
    d = torch.cdist(n, n, compute_mode="donot_use_mm_for_euclid_dist")
    pairs = d[~torch.eye(e, dtype=torch.bool, device=d.device)]
    width = pairs.median() if sigma is None else torch.as_tensor(sigma, device=d.device)
    # Equal frames have no median distance to go by: they are joined at full weight.
    w = torch.exp(-((d / width.clamp_min(torch.finfo(torch.float64).tiny)) ** 2))
    w.fill_diagonal_(0)
    if neighbours is not None:
        near = torch.full_like(d, False, dtype=torch.bool)
        order = d.clone().fill_diagonal_(torch.inf).argsort(dim=-1, stable=True)[:, :neighbours]
        near.scatter_(1, order, True)
        w = w * (near | near.T)
    return (torch.diag(w.sum(-1)) - w).to(torch.complex64)
