"""The k-space of a stack of layers at rest in the closed form (``scanner_closed``): over the cells of a
layer the readout sum over x, then a matrix transform each over y and z. SIMULATED.

What a cell does in the samples of a readout is the larger part of the work. The encodings of a phase
contrast scan are sequences whose readouts are the same but for lines and amplitudes, so
:class:`Encodings` sums all of them when the first is asked for.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.scanner_sequence import echo_amplitude, refuse_unsteady

__all__ = ["Encodings", "at_rest"]

#: Cycles/m that turn no cell by what single precision holds.
_SAME = 1e-9


class Encodings:
    """The sequences ``files`` that one scan plays in turn on the same object, of each the readouts
    ``lines`` (None: all). Whoever scans them passes this to every scan."""

    def __init__(self, files: Sequence[Any], lines: Sequence[Any]) -> None:
        self._left = list(zip(files, lines, strict=True))
        self._found: dict[int, Any] = {}

    def of(
        self, seq: Any, a: dict, read: Callable[[Any, Any], dict],
        scan: Callable[[list[dict]], list[Any]],
    ) -> Any:  # fmt: skip
        """``scan([a])[0]`` for ``seq``, which ``read(seq, lines)`` found to be ``a``."""
        if id(seq) not in self._found:
            later = [(s, read(s, lines)) for s, lines in self._left if s is not seq]
            later = [(s, b) for s, b in later if _alike(a, b)]
            of = [seq, *(s for s, _ in later)]
            self._found |= zip(map(id, of), scan([a, *(b for _, b in later)]), strict=True)
        self._left = [(s, lines) for s, lines in self._left if s is not seq]
        return self._found.pop(id(seq))


def _alike(a: dict, b: dict) -> bool:
    """Whether a cell does the same in the samples of a readout of either. The moments of files that
    differ in a lobe sum to a k that differs in the last bits of double precision."""
    same = all(np.array_equal(a[n], b[n]) for n in ("t", "dephasing"))
    return same and a["kx"].shape == b["kx"].shape and bool(np.abs(a["kx"] - b["kx"]).max() < _SAME)


def at_rest(
    reads: Sequence[dict], layers: Sequence[Any], fields: tuple[Any, Any, Any], *,
    matrix: tuple[int, int], z_mm: Sequence[float], layer_mm: float, weight: float, scales: Any,
    t2_prime: Any, spread: Any, adc_known: bool, ideal_spoiling: bool, amplitude: Any = None,
) -> list[Any]:  # fmt: skip
    """``(coil, line, nx)`` of each of ``reads``, what ``read_cartesian`` found of sequences whose
    readouts are alike. Of an echo train, alone, ``amplitude(i, maps, b1)`` gives layer ``i``'s
    ``(echo, h, w)``, and ``a["echo"]`` the echo of every line. ``fields`` is
    ``(coils (coil, L, h, w), b0, b1)`` over the layers. Layers that are one object (a slice
    profile's bins) are summed before the transform."""
    import torch

    coils, b0, b1 = fields
    device = coils.device
    ny, nx = matrix
    _, count, h, w = coils.shape
    os = w // nx
    fov = layers[0].fov_mm

    def on(values: Any) -> Any:
        return torch.as_tensor(np.asarray(values, dtype=np.float64), device=device)

    x, y = _position(w, nx, fov[1], os, device), _position(h, ny, fov[0], os, device)
    a = reads[0]
    kx, t, dephasing = on(a["kx"]), on(a["t"]), on(a["dephasing"])
    ex = _phasor(x[:, None] * kx) * _band(kx, w, fov[1]).float()
    sums = [
        _Sum(
            read, on, y, fov[0], z_mm, layer_mm, weight, None if amplitude is None else read["echo"]
        )
        for read in reads
    ]
    shared = amplitude is None and all(m is layers[0] for m in layers)
    for group in [range(count)] if shared else [[i] for i in range(count)]:
        maps, i = layers[group[0]], group[0]
        occupied = maps.pd > 0
        t2 = torch.where(occupied, maps.t2_ms, 1.0) * 1e-3
        rate = t.float() / t2[..., None]
        if t2_prime is not None:
            rate = rate + dephasing.float().abs() / (t2_prime[i][..., None] * 1e-3)
        f = b0[i] + maps.ppm * (GAMMA_MHZ_T * float(maps.field_t))
        # exp(-rate - 2 pi i f tau) ex: a few hundred turns at most, which float32 holds to 1e-5.
        angle = (-2.0 * math.pi) * (f[..., None] * dephasing.float())
        time = torch.polar(torch.exp(-rate), angle) * ex
        if spread is not None:
            # The mean phase factor of the spread across the voxel along x, y and z.
            width = spread[:, i] if spread.ndim == 4 else spread
            time = time * torch.sinc(width.permute(1, 2, 0)[..., None] * dephasing.float()).prod(2)
        time = torch.where(occupied[..., None], time, 0.0)
        coil = coils[:, i].permute(1, 0, 2)  # (h, coil, w)
        for one in sums:
            if amplitude is None:
                amp = torch.stack([
                    echo_amplitude(
                        one.read, maps, b1[j], scales[j], adc_known, ideal_spoiling, one.checks
                    )
                    for j in group
                ])  # fmt: skip
            else:
                amp = amplitude(i, maps, b1[i])
            one.add(amp.to(torch.complex64), list(group), coil, time)
    return [one.kspace(on, 1.0 / (os * os * math.sqrt(ny * nx))) for one in sums]


def _position(cells: int, n: int, length_mm: float, os: int, device: Any) -> Any:
    import torch

    j = torch.arange(cells, dtype=torch.float64, device=device)
    return ((j + 0.5) / os - n // 2 - 0.5) / n * length_mm * 1e-3


def _band(k: Any, cells: int, length_mm: float) -> Any:
    return (k.abs() <= 0.5 * cells / (length_mm * 1e-3) * (1.0 + 1e-9)).double()


def _phasor(turns: Any) -> Any:
    import torch

    angle = (-2.0 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)


class _Sum:
    """The k-space of one sequence, layer by layer."""

    def __init__(
        self, read: dict, on: Callable[[Any], Any], y: Any, fov_mm: float, z_mm: Sequence[float],
        layer_mm: float, weight: float, echo: Any,
    ) -> None:  # fmt: skip
        import torch

        ky_of, iy = np.unique(np.round(read["ky"], 6), return_inverse=True)
        kz_of, iz = np.unique(np.round(read["kz"], 6), return_inverse=True)
        ky, kz = on(ky_of), on(kz_of)
        self.ey = _phasor(ky[:, None] * y) * _band(ky, len(y), fov_mm).float()[:, None]
        depth = torch.sinc(kz * layer_mm * 1e-3) * weight
        self.ez = _phasor(kz[:, None] * on(z_mm) * 1e-3) * depth.float()[:, None]
        self.at_y, self.at_z = (torch.as_tensor(v, device=ky.device) for v in (iy, iz))
        self.train = None if echo is None else torch.as_tensor(echo, device=ky.device)
        self.read, self.checks, self.out = read, [], None

    def add(self, amp: Any, group: list[int], coil: Any, time: Any) -> None:
        """Adds the layers ``group`` with ``amp`` ``(layer or echo, h, w)``, ``coil`` ``(h, coil, w)``
        and ``time`` ``(h, w, nx)``, what a cell does in the samples."""
        import torch

        # The layers of a group share the readout sum, so their kz weights go in ahead of it; a
        # layer on its own takes one readout sum, and its weights go on afterwards.
        many = len(group) > 1
        if many:
            with exact_products(amp):
                amp = torch.einsum("zl,lhw->zhw", self.ez[:, group], amp)
        # The readout sum of every row, (kz or 1, h, coil, nx).
        with exact_products(amp):
            if self.train is None:
                g = torch.stack([torch.bmm(coil * z[:, None], time) for z in amp])
            else:  # every echo of a train in one product
                seen = coil[:, None] * amp.permute(1, 0, 2)[:, :, None]
                g = torch.bmm(seen.flatten(1, 2), time).unflatten(1, (len(amp), -1)).movedim(1, 0)
            part = torch.einsum("yh,zhcn->zycn", self.ey, g)
        if self.train is not None:  # one line each, of its own echo
            part = part[self.train, self.at_y] * self.ez[self.at_z, group[0], None, None]
        elif not many:
            part = self.ez[:, group[0], None, None, None] * part
        self.out = part if self.out is None else self.out + part

    def kspace(self, on: Callable[[Any], Any], scale: float) -> Any:
        import torch

        if self.checks:
            refuse_unsteady(self.checks)
        pick = self.out if self.train is not None else self.out[self.at_z, self.at_y]
        turn = on(self.read["phase"])
        pick = pick * torch.polar(torch.ones_like(turn), turn).to(torch.complex64)[:, None, None]
        return pick.permute(1, 0, 2).contiguous() * scale
