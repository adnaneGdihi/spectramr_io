r"""The field of the object apart from that of the scanner, from the phase of one scan or of many scanners.

The field of an object grows with the static field and keeps its value in ppm; that of a shim does not. For the scans
``s`` of one object that lies still,

.. math:: f_s(r) = \bar\gamma B_s\, \delta(r) + \sum_k c_{sk} h_k(r)

``invariant_field`` takes what the scanner adds as known and finds ``delta`` in every voxel, wrapped phases included.
``separate_fields`` knows only that the scanner's part lies in the smooth patterns ``h_k`` and finds both. It cannot find
everything: ``delta + g`` and ``c_s - gamma B_s g`` give the same data for any ``g`` in the span of ``h_k``, whatever the
number of scanners. The result has no such part in ``delta``; it is in the scanner's. With one scan this is the usual
removal of a background field by its harmonics.

Signs are those of ``play`` (``phase_budget``): a positive frequency turns the phase down. Tensors run on their device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io.nuclei import GAMMA_MHZ_T

__all__ = ["InvariantField", "echo_frequency", "invariant_field", "separate_fields"]

#: Values of ``(scan, echo, voxel, shift)`` held at once.
_AT_ONCE = 1 << 25


@dataclass(frozen=True)
class InvariantField:
    """Float32 on the grid of the images, 0 outside the mask. ``ppm`` is the field of the object from all scans and
    ``held_out_ppm`` ``(S, ...)`` that without the scan ``s``. The spreads are circular standard deviations over the scans,
    radians, of the phase of the first echo: as measured, without the scanner's part, and without the object's too, each
    scan corrected with the field that the others give. A voxel whose last one is at the noise looks the same on
    every scanner once corrected."""

    ppm: Any
    held_out_ppm: Any
    spread_measured: Any
    spread_known_removed: Any
    spread_corrected: Any


def _spread(z: Any) -> Any:
    """Circular standard deviation over the first axis of complex ``z``."""
    import torch

    unit = z / z.abs().clamp_min(torch.finfo(z.real.dtype).tiny)
    return (-2.0 * unit.mean(0).abs().clamp(1e-12, 1.0).log()).sqrt()


def _peak(score: Any, low: float, step: float) -> Any:
    """Place of the largest of ``score`` ``(..., G)``, between the grid by the parabola through three values."""
    at = score.argmax(-1, keepdim=True).clamp(1, score.shape[-1] - 2)
    a, b, c = (score.gather(-1, at + i).squeeze(-1) for i in (-1, 0, 1))
    bend = (a - 2.0 * b + c).clamp_max(-1e-12)
    return low + step * (at.squeeze(-1) + (0.5 * (a - c) / bend).clamp(-1.0, 1.0))


def invariant_field(
    images: Any, noise_std: Any, *, field_t: Any, tau_s: Any, known: Any, mask: Any,
    max_ppm: float = 5.0, step_ppm: float = 0.01,
) -> InvariantField:  # fmt: skip
    """The :class:`InvariantField` of ``images`` ``(S, E, ...)``, complex and combined with their coil maps. ``noise_std``
    ``(S, ...)`` is their noise, ``field_t`` ``(S,)``, ``tau_s`` ``(S, E)``, ``known`` ``(S, E, ...)`` the phase in radians that the
    scanner adds and ``mask`` ``(...)`` bool. The shift of a voxel is the one within ``max_ppm`` that explains its phases
    best, each weighted by its signal to noise, with a magnitude of its own in every image."""
    import torch

    s, e = images.shape[:2]
    if s < 2:
        raise ValueError("invariant_field: needs at least two scans; one goes to separate_fields")
    if known.shape != images.shape or noise_std.shape != (s, *images.shape[2:]):
        raise ValueError("invariant_field: known or noise_std does not have the shape of images")
    if not 0.0 < step_ppm < max_ppm:
        raise ValueError(
            f"invariant_field: needs 0 < step_ppm < max_ppm, got {step_ppm}, {max_ppm}"
        )
    device = images.device
    z = images[:, :, mask]
    left = z * torch.polar(torch.ones_like(z.real), -known[:, :, mask].to(z.real))
    field, tau = (torch.as_tensor(v, dtype=torch.float64, device=device) for v in (field_t, tau_s))
    rate = -2.0 * math.pi * GAMMA_MHZ_T * field[:, None] * tau
    count = 2 * round(max_ppm / step_ppm) + 1
    grid = -max_ppm + step_ppm * torch.arange(count, dtype=torch.float64, device=device)
    turn = (rate[..., None] * grid).remainder(2.0 * math.pi)
    cos, sin = (f(turn).float() for f in (torch.cos, torch.sin))
    scaled = (left / noise_std[:, None, mask]).to(torch.complex64)
    every, without = [], []
    for part in scaled.split(max(1, _AT_ONCE // (s * e * count)), dim=2):
        # (scan, echo, voxel, shift): the part of the signal along the phase of each shift.
        fit = part.real[..., None] * cos[:, :, None] + part.imag[..., None] * sin[:, :, None]
        score = fit.clamp_min(0.0).square().sum(1)
        total = score.sum(0)
        every.append(_peak(total, -max_ppm, step_ppm))
        without.append(_peak(total - score, -max_ppm, step_ppm))
    ppm, held = torch.cat(every), torch.cat(without, 1)
    own = (rate[:, :1] * held.double()).to(z.real)
    corrected = left[:, 0] * torch.polar(torch.ones_like(own), -own)

    def whole(values: Any) -> Any:
        out = torch.zeros((*values.shape[:-1], *mask.shape), dtype=torch.float32, device=device)
        out[..., mask] = values.float()
        return out

    return InvariantField(
        whole(ppm), whole(held), *(whole(_spread(v)) for v in (z[:, 0], left[:, 0], corrected))
    )


def echo_frequency(images: Any, tau_s: Any) -> Any:
    """Off-resonance in Hz, float64 ``(..., ny, nx)``, from the first two echoes of ``images`` ``(..., E, ny, nx)``, free of any
    phase that does not grow with time; ``tau_s`` ``(..., E)``. Wraps at half a turn between the two."""
    import torch

    tau = torch.as_tensor(tau_s, dtype=torch.float64, device=images.device)
    gap = tau[..., 1] - tau[..., 0]
    angle = (images[..., 1, :, :] * images[..., 0, :, :].conj()).angle().double()
    return -angle / (2.0 * math.pi * gap[..., None, None])


def separate_fields(
    frequency_hz: Any, weight: Any, *, field_t: Any, basis: Any, mask: Any
) -> tuple[Any, Any]:
    """``(tissue_ppm (...), scanner_hz (S, ...))``, float32, of ``frequency_hz`` ``(S, ...)`` by weighted least squares.
    ``weight`` ``(S, ...)`` is one over the variance, ``basis`` ``(K, ...)`` the patterns of the scanner (``b0_harmonics``) and
    ``mask`` ``(...)`` bool. ``tissue_ppm`` has no part in ``basis`` (module docstring); outside the mask it is 0, while
    ``scanner_hz`` goes on by its patterns."""
    import torch

    y, w, h = frequency_hz[:, mask].double(), weight[:, mask].double(), basis[:, mask].double()
    s, k = len(y), len(h)
    if h.shape[1] <= k:
        raise ValueError(f"separate_fields: {h.shape[1]} voxels for {k} patterns")
    a = GAMMA_MHZ_T * torch.as_tensor(field_t, dtype=torch.float64, device=y.device)[:, None]
    total = (w * a * a).sum(0).clamp_min(torch.finfo(torch.float64).tiny)
    c = y.new_zeros(s, k)
    if (
        s > 1
    ):  # the tissue is eliminated voxel by voxel, which leaves K unknowns a scan; nothing of one scan
        share = ((w * a / total.sqrt())[:, None] * h).flatten(0, 1)
        each = torch.einsum("sv,kv,lv->skl", w, h, h)
        normal = torch.block_diag(*each) - share @ share.T
        best = (w * a * y).sum(0) / total
        right = torch.einsum("sv,kv->sk", w * (y - a * best), h)
        # Singular by the K patterns that data cannot place: the pseudo-inverse leaves them out.
        c = (torch.linalg.pinv(normal, rtol=1e-9, hermitian=True) @ right.flatten()).view(s, k)
    tissue = (w * a * (y - c @ h)).sum(0) / total
    smooth = torch.linalg.lstsq((h * total.sqrt()).T, (tissue * total.sqrt())[:, None]).solution[
        :, 0
    ]
    tissue, c = tissue - smooth @ h, c + a * smooth
    out = torch.zeros(mask.shape, dtype=torch.float32, device=y.device)
    out[mask] = tissue.float()
    return out, torch.einsum("sk,k...->s...", c, basis.double()).float()
