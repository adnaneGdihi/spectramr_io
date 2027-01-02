"""The Fourier sum of a regular 3-D grid of cells at any points and its adjoint, on the tensors' device.

``y_j = sum_n x_n exp(-2 pi i k_j . (n - c))`` by gridding: divide by the transform of a
Kaiser-Bessel window, pad to twice the cells, FFT, and interpolate each point from its ``WIDTH^3``
neighbours. Window and oversampling are those of the 2-D ``kernels/nufft``, which has no third axis;
the FFT is torch's. Points on the lines of a lattice need none of it: ``Lattice3d`` sums one axis
after another, which is exact and far cheaper. So is an axis of one cell, a phase per point.

``nufft3d_forward`` and ``nufft3d_adjoint`` take a trajectory as the 2-D kernels do. They are rows of
``coverage.TENSOR_OPS``, and build the points on each call: an iteration keeps ``trajectory_points``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import MutableMapping, Sequence
from typing import Any

from spectramr_io.dispatch import exact_products

__all__ = [
    "Lattice3d", "Points3d", "nufft3d_adjoint", "nufft3d_forward", "points_of", "trajectory_points",
]  # fmt: skip

FORWARD = "nufft:forward3d"
ADJOINT = "nufft:adjoint3d"
#: The largest angle a trajectory takes, a few float32 steps above pi (``kernels/nufft/plan.rs``).
_EDGE = 3.1415927410125732 * (1.0 + 8.0 * 2.0**-23)

#: Taps per axis and the shape of the window on a grid twice as fine: the relative error is about 1e-5.
WIDTH = 6
_ALPHA = 2.34 * WIDTH
#: Complex values gathered at once.
_CHUNK = 1 << 26


def _apodisation(n: int, device: Any) -> Any:
    """One over the window's transform at the cells of one axis, float32."""
    import torch

    at = (torch.arange(n, dtype=torch.float64, device=device) - n // 2) / (2 * n)
    z = (_ALPHA**2 - (math.pi * WIDTH * at) ** 2).sqrt()  # real: |at| <= 1/4
    i0 = torch.special.i0(torch.tensor(_ALPHA, dtype=torch.float64, device=device))
    return (i0 * z / (WIDTH * torch.sinh(z))).float()


class Points3d:
    """The points ``k`` ``(3, M)``, float64, in cycles per cell along ``(z, y, x)``, for a grid of
    ``cells`` ``(L, h, w)`` whose origin is at index ``origin`` ``(z, y, x)`` (a half is fine). Points beyond half a
    cycle per cell take the sum all the same."""

    def __init__(self, k: Any, cells: tuple[int, int, int], origin: tuple[float, ...]) -> None:
        import torch

        if k.dtype != torch.float64 or k.ndim != 2 or k.shape[0] != 3 or len(cells) != 3:
            raise ValueError(f"Points3d: k must be float64 (3, M), got {k.dtype} {tuple(k.shape)}")
        gridded = [a for a, n in enumerate(cells) if n > 1]
        if not bool(torch.isfinite(k).all() & (k[gridded].abs() <= 8.0).all()):
            raise ValueError("Points3d: a point is not finite or beyond 8 cycles per cell")
        self.cells, self.count, device = tuple(cells), k.shape[1], k.device
        self.per_line = 1
        self._apod = [_apodisation(n, device) for n in cells]
        i0 = torch.special.i0(torch.tensor(_ALPHA, dtype=torch.float64, device=device))
        tap = torch.arange(WIDTH, dtype=torch.float64, device=device)
        self._weights, self._first, self._rows, self._ramp = [], [], [], []
        for a, n in enumerate(cells):
            if n == 1:
                first = torch.zeros(self.count, dtype=torch.long, device=device)
                self._weights.append(torch.ones((self.count, 1), device=device))
                self._first.append(first)
                self._rows.append(first[:1])
                self._ramp.append(torch.ones(1, dtype=torch.complex128, device=device))
                self._apod[a] = torch.ones(1, device=device)
                continue
            u = k[a] * (2 * n)
            first = torch.floor(u - WIDTH / 2) + 1
            d = (u - first)[:, None] - tap
            inside = (1.0 - (2.0 * d / WIDTH) ** 2).clamp_min(0.0)
            self._weights.append((torch.special.i0(_ALPHA * inside.sqrt()) / i0).float())
            # Only the band the points reach is kept of the spectrum.
            low, high = (int(v) for v in torch.stack([first.min(), first.max()]).tolist())
            rows = torch.arange(low, high + WIDTH, device=device)
            self._first.append((first - low).long())
            self._rows.append(rows % (2 * n))
            turns = rows.double() * (n // 2) / (2 * n)
            self._ramp.append(torch.polar(torch.ones_like(turns), 2 * math.pi * (turns % 1.0)))
        turns = sum(k[a] * (n // 2 - origin[a]) for a, n in enumerate(cells))
        self._shift = torch.polar(torch.ones_like(turns), -2 * math.pi * (turns % 1.0))
        self._ramp = [r.to(torch.complex64) for r in self._ramp]
        self._shift = self._shift.to(torch.complex64)

    def lines(self, some: Any) -> Points3d:
        """Of the points of lines, as ``points_of`` takes them, those of the lines ``some``."""
        out = copy.copy(self)
        out.count = len(some) * self.per_line
        pick = lambda v: v.unflatten(0, (-1, self.per_line))[some].flatten(0, 1)  # noqa: E731
        out._weights = [pick(v) for v in self._weights]
        out._first = [pick(v) for v in self._first]
        out._shift = pick(self._shift)
        return out

    def forward(self, x: Any) -> Any:
        """``(C, L, h, w)`` complex64 to ``(C, M)``. A few volumes at once cost little more than one:
        their neighbours are read together."""
        import torch

        if x.dtype != torch.complex64 or tuple(x.shape[1:]) != self.cells:
            raise ValueError(
                f"Points3d: x must be complex64 (C, {self.cells}), got {x.dtype} {tuple(x.shape)}"
            )
        if not len(x):
            return x.new_zeros((0, self.count))
        for axis in (3, 2, 1):
            shape = [1, 1, 1, 1]
            shape[axis] = -1
            a = axis - 1
            if self.cells[a] == 1:
                continue
            x = torch.fft.fft(x * self._apod[a].view(shape), n=2 * x.shape[axis], dim=axis)
            x = x.index_select(axis, self._rows[a]) * self._ramp[a].view(shape)
        coils, _, ky, kx = x.shape
        flat = torch.view_as_real(x.flatten(1).T.contiguous()).flatten(1)
        (wz, wy, wx), (fz, fy, fx) = self._weights, self._first
        across, down = (torch.arange(w.shape[1], device=x.device) for w in (wx, wy))
        plane = (down[:, None] * kx + across).flatten()
        out = flat.new_zeros((self.count, 2 * coils))
        size = max(1, _CHUNK // (coils * WIDTH**2))
        for at in range(0, self.count, size):
            s = slice(at, at + size)
            corner = (fz[s] * ky + fy[s]) * kx + fx[s]
            wyx = (wy[s][:, :, None] * wx[s][:, None, :]).flatten(1)
            for t in range(wz.shape[1]):
                index = (corner + t * ky * kx)[:, None] + plane
                out[s] += torch.nn.functional.embedding_bag(
                    index, flat, mode="sum", per_sample_weights=wyx * wz[s][:, t, None]
                )
        out = torch.view_as_complex(out.view(self.count, coils, 2).contiguous())
        return (out * self._shift[:, None]).T

    def adjoint(self, y: Any, weights: Any = None) -> Any:
        """``(C, M)`` complex64, times ``weights`` ``(M,)`` float32 if given, to ``(C, L, h, w)``: the
        conjugate transpose of ``forward``. On CUDA the order of the sums, so the last bits, changes from
        call to call unless torch is set to deterministic algorithms; on the CPU they take one thread."""
        import torch

        if y.dtype != torch.complex64 or y.ndim != 2 or y.shape[1] != self.count:
            raise ValueError(
                f"Points3d: y must be complex64 (C, {self.count}), got {y.dtype} {tuple(y.shape)}"
            )
        turn = self._shift.conj()
        if weights is not None:
            if weights.dtype != torch.float32 or tuple(weights.shape) != (self.count,):
                raise ValueError(f"Points3d: weights must be float32 ({self.count},)")
            turn = turn * weights
        if not len(y):
            return y.new_zeros((0, *self.cells))
        coils = y.shape[0]
        values = torch.view_as_real((y * turn).T.contiguous()).flatten(1)
        kz, ky, kx = (len(r) for r in self._rows)
        (wz, wy, wx), (fz, fy, fx) = self._weights, self._first
        across, down = (torch.arange(w.shape[1], device=y.device) for w in (wx, wy))
        plane = (down[:, None] * kx + across).flatten()
        flat = values.new_zeros((kz * ky * kx, 2 * coils))
        size = max(1, _CHUNK // (coils * WIDTH**2))
        for at in range(0, self.count, size):
            s = slice(at, at + size)
            index = ((fz[s] * ky + fy[s]) * kx + fx[s])[:, None] + plane
            wyx = (wy[s][:, :, None] * wx[s][:, None, :]).flatten(1)
            part = (values[s][:, None] * wyx[:, :, None]).flatten(0, 1)
            for t in range(wz.shape[1]):
                w = wz[s][:, t, None].expand(wyx.shape).reshape(-1, 1)
                flat.index_add_(0, (index + t * ky * kx).flatten(), part * w)
        x = torch.view_as_complex(flat.view(-1, coils, 2)).T.reshape(coils, kz, ky, kx)
        for axis in (1, 2, 3):
            a, n = axis - 1, self.cells[axis - 1]
            if n == 1:
                continue
            shape = [1, 1, 1, 1]
            shape[axis] = -1
            x = x * self._ramp[a].conj().view(shape)
            whole = x.new_zeros((*x.shape[:axis], 2 * n, *x.shape[axis + 1 :]))
            whole.index_add_(axis, self._rows[a], x)
            # The inverse without its 1 / 2n is the conjugate transpose of the padded FFT.
            x = torch.fft.ifft(whole, dim=axis, norm="forward").narrow(axis, 0, n)
            x = x * self._apod[a].view(shape)
        return x


def phasor(k: Any, n: int, centre: float) -> Any:
    """``(len(k), n)``: what ``n`` cells from ``-centre`` on turn at ``k`` cycles per cell."""
    import torch

    at = torch.arange(n, dtype=torch.float64, device=k.device) - centre
    turns = k[:, None] * at
    angle = (-2.0 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)


class Lattice3d:
    """``Points3d`` for lines of ``nx`` points that all have the same ``k`` along x and each one
    ``k`` along y and z: ``line`` ``(2, lines)`` of z and y, ``along`` ``(nx,)``."""

    def __init__(
        self, line: Any, along: Any, cells: tuple[int, int, int], origin: tuple[float, ...]
    ) -> None:
        import torch

        self._pick, self._sums = [], []
        for a in (0, 1):
            distinct, index = torch.unique(line[a], return_inverse=True)
            self._pick.append(index)
            self._sums.append(phasor(distinct, cells[a], origin[a]))
        self._sums.append(phasor(along, cells[2], origin[2]))

    def lines(self, some: Any) -> Lattice3d:
        """The transform of the lines ``some`` alone."""
        out = copy.copy(self)
        out._pick = [v[some] for v in self._pick]
        return out

    def forward(self, x: Any) -> Any:
        """``(C, L, h, w)`` complex64 to ``(C, lines * nx)``."""
        ez, ey, ex = self._sums
        with exact_products(x):
            planes = (ey @ (x @ ex.T)).movedim(1, 2)  # (C, y, L, nx)
            out = (ez @ planes).movedim(1, 2)  # (C, z, y, nx)
        return out[:, self._pick[0], self._pick[1]].flatten(1)


def points_of(k: Any, cells: tuple[int, int, int], origin: tuple[float, ...]) -> Any:
    """The transform of ``k`` ``(3, lines, nx)``: a ``Lattice3d`` if the points lie on one to within
    ``1e-7`` cycles per cell, else ``Points3d``."""
    import torch

    line, along = k[:2].mean(-1), k[2].mean(0)
    off = torch.stack([(k[:2] - line[..., None]).abs().amax(), (k[2] - along).abs().amax()])
    line = (line * 1e7).round() * 1e-7
    spread = [torch.unique(v).numel() for v in line]
    if float(off.amax()) <= 1e-7 and spread[0] * spread[1] <= 4 * line.shape[1]:
        return Lattice3d(line, along, cells, origin)
    out = Points3d(k.flatten(1), cells, origin)
    out.per_line = k.shape[2]
    return out


def trajectory_points(traj: Any, size: Sequence[int]) -> Points3d:
    """The points of ``traj`` ``(3, M)`` float32 in radians per voxel, row 0 on image axis 0, for
    volumes ``size`` ``(D, H, W)`` centred at ``size // 2``: the 2-D kernels' convention. An angle
    that is not finite or outside ``[-pi, pi]`` is refused, which waits for the device."""
    import torch

    if traj.dtype != torch.float32 or traj.ndim != 2 or traj.shape[0] != 3 or not traj.shape[1]:
        raise ValueError(
            f"traj must be float32 (3, M), M > 0, got {traj.dtype} {tuple(traj.shape)}"
        )
    cells = tuple(int(n) for n in size)
    if len(cells) != 3 or min(cells) < 1:
        raise ValueError(f"size must be three positive sides, got {tuple(size)}")
    k = traj.double()
    if not bool((k.abs() <= _EDGE).all()):  # false for a NaN too
        raise ValueError("traj: an angle is not finite or outside [-pi, pi] (radians per voxel)")
    return Points3d(k / (2 * math.pi), cells, tuple(n // 2 for n in cells))


def forward_entry(traj: Any, images: Any, *, frame: Any = None) -> Any:
    """The op's entry on both devices; torch takes the caller's stream, so ``frame`` is not read."""
    if images.ndim < 3:
        raise ValueError(f"{FORWARD}: images must be (..., D, H, W), got {tuple(images.shape)}")
    lead, size = images.shape[:-3], images.shape[-3:]
    out = trajectory_points(traj, size).forward(
        images.flatten(0, -4) if len(lead) else images[None]
    )
    return out.reshape(*lead, traj.shape[1])


def adjoint_entry(
    traj: Any, samples: Any, weights: Any = None, *, size: Sequence[int], frame: Any = None
) -> Any:
    """The op's entry on both devices; torch takes the caller's stream, so ``frame`` is not read."""
    points = trajectory_points(traj, size)
    if samples.ndim < 1 or samples.shape[-1] != points.count:
        raise ValueError(
            f"{ADJOINT}: samples must be (..., {points.count}), got {tuple(samples.shape)}"
        )
    out = points.adjoint(samples.flatten(0, -2) if samples.ndim > 1 else samples[None], weights)
    return out.reshape(*samples.shape[:-1], *points.cells)


def nufft3d_forward(
    traj: Any, images: Any, *, provenance: MutableMapping[str, Any] | None = None
) -> Any:
    """``y_j = sum_n x_n exp(-i k_j . (n - N // 2))`` of every complex64 volume of ``images``
    ``(..., D, H, W)``, as ``(..., M)``; ``traj`` as ``trajectory_points`` takes it. The volumes go
    through together, with up to eight times their cells each: split a large batch."""
    from spectramr_io import dispatch

    return dispatch.op(FORWARD, traj, images, provenance=provenance)


def nufft3d_adjoint(
    traj: Any,
    samples: Any,
    size: Sequence[int],
    weights: Any = None,
    *,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``x_n = sum_j w_j y_j exp(+i k_j . (n - N // 2))``: the adjoint of ``nufft3d_forward``, of
    complex64 ``samples`` ``(..., M)`` and float32 ``weights`` ``(M,)``, on volumes of ``size``."""
    from spectramr_io import dispatch

    return dispatch.op(ADJOINT, traj, samples, weights, size=size, provenance=provenance)
