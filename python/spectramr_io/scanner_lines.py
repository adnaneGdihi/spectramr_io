"""The closed form of a volume whose scanner errs or whose patient moves: every line of k-space at
the moment its gradients really played, of the object as it lay at that excitation.

``scanner_factor`` reduces what the lines see to a few weighted copies of the object; each is one
non-uniform Fourier transform to all samples, whatever the errors and the number of poses. Assumed
beyond ``scanner_closed``: the steady state of a line is that of its own pose. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from spectramr_io import _native, scanner_errors
from spectramr_io._kept import Kept, frozen
from spectramr_io.dispatch import exact_products
from spectramr_io.eddy_order import carried_gradients, carried_k
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.nufft_3d import points_of
from spectramr_io.scanner_echo_lines import Trains
from spectramr_io.scanner_factor import Cells, Factor, skeleton
from spectramr_io.scanner_line_terms import active_terms, line_terms
from spectramr_io.scanner_sequence import echo_amplitude, refuse, refuse_unsteady
from spectramr_io.sequence_blocks import GAMMA_HZ_PER_T

__all__ = ["played_kspace"]

#: Relative error the expansion may leave on the cells it is chosen on, and the transforms it may
#: take: a scan that needs more is refused.
TOLERANCE, MAX_TERMS = 3e-4, 512
#: Random lines, samples of a line and random cells the expansion is chosen on.
_LINES, _SAMPLES, _CELLS = 192, 12, 256
#: Lines fitted at once.
_CHUNK = 256
#: Volumes transformed at once.
_VOLUMES = 16
_PLAYED = Kept(4)


def _played(seq: Any, a: dict, errors: Any, scanner: Any, on: Any) -> tuple[Any, dict | None]:
    """``k`` ``(line, sample, 3)`` in cycles/m and, with concomitant fields, their gradients."""
    import torch

    lines, bent = a["readouts"], bool(scanner.concomitant)
    delay = [v * 1e-6 for v in errors.gradient_delay_us]
    eddy = [(v, t * 1e-3) for v, t in errors.eddy if v]
    if not (any(delay) or eddy or bent or {"eddy_cross", "eddy_b0"} & {*active_terms(errors)}):
        ky, kz, kx = on(a["ky"])[:, None], on(a["kz"])[:, None], on(a["kx"])[None]
        return torch.stack(torch.broadcast_tensors(kx, ky, kz), -1), None
    if a["spin_echo"]:
        raise refuse("gradient errors and concomitant fields of a spin echo are not in it")
    given = (float(scanner.field_t), delay, eddy, bent)
    row = _PLAYED.of(seq.native, frozen(given), lambda: _native.sequence_lines(seq.native, *given))
    k = on(carried_k(errors, row["q"][lines], a["t"], lines))
    if not bent:
        return k, None
    maxwell = {name: on(row[name][lines]) for name in ("nodes", "before", "mid_s", "grad")}
    carried_gradients(errors, maxwell, lines, on)
    maxwell |= {
        "run_of_sample": on(row["run_of_sample"]).long(),
        "larmor_hz": GAMMA_HZ_PER_T * float(scanner.field_t),
        "axis": "xyz".index(scanner.b0_axis),
    }
    return k, maxwell


def _candidates(k: Any, pose: Any, cells: Cells, more: int) -> tuple[Any, Any, Any]:
    """Lines, samples and cells to choose the expansion on: random ones, ``more`` times as many as
    usual, and the extreme ones."""
    import torch

    device, g = k.device, torch.Generator().manual_seed(0)
    count, nx = k.shape[:2]

    def drawn(n: int, size: int) -> Any:
        return torch.randperm(n, generator=g)[:size].to(device)

    def ends(v: Any) -> Any:
        return torch.stack([v.argmin(-1), v.argmax(-1)]).flatten()

    ky, kz = k[:, nx // 2, 1], k[:, nx // 2, 2]
    lines = [drawn(count, more * _LINES), ends(torch.stack([ky, kz, ky + kz, ky - kz]))]
    if pose is not None:
        change = torch.nonzero(pose[1:] != pose[:-1]).flatten() + 1
        lines.append(change[:: max(1, len(change) // 32)])
    samples = torch.linspace(0, nx - 1, min(nx, more * _SAMPLES), device=device).round().long()
    x, y, z = cells.where
    far = torch.stack([x, y, z, x + y, x - y, x * x + y * y + z * z]).float()
    maps = torch.stack([cells.t2_s.float(), (cells.b0_hz + cells.ppm_hz).float()])
    picked = torch.cat([drawn(x.numel(), more * _CELLS), ends(far), ends(maps)])
    return torch.unique(torch.cat(lines)), samples, picked


def _expansion(factor: Factor, cells: Cells) -> tuple[Any, Any, Any, float]:
    """``(lines (n,), samples (n,), T (line * sample, n), error)``, chosen on more lines and cells when
    it does not hold away from the first choice."""
    for more in (1, 2, 4):
        *chosen, error = _expanded(factor, cells, more)
        if error <= 10.0 * TOLERANCE:
            return *chosen, error
    raise refuse(f"its expansion is off by {error:.1e} away from where it was chosen")


def _expanded(factor: Factor, cells: Cells, more: int) -> tuple[Any, Any, Any, float]:
    import torch

    count, nx = factor.k.shape[:2]
    pose = None if factor.poses is None else factor.poses[2]
    lines, samples, picked = _candidates(factor.k, pose, cells, more)
    few = cells.take(picked)
    rows = factor.at(lines, samples, few).flatten(0, 1).flatten(1)
    chosen, error = skeleton(rows, TOLERANCE, MAX_TERMS)
    if error >= TOLERANCE:
        raise refuse(
            f"{len(chosen)} transforms leave a relative error of {error:.1e}: the errors of this "
            "scanner are too large for it"
        )
    # A small system, solved on the host in double precision.
    inverse = torch.linalg.pinv(rows[chosen].to(torch.complex128).cpu(), rcond=1e-7)
    inverse = inverse.to(rows.device, torch.complex64)
    every, fits = torch.arange(nx, device=rows.device), []
    with exact_products(rows):
        for some in torch.arange(count, device=rows.device).split(_CHUNK):
            fits.append(factor.at(some, every, few).flatten(0, 1).flatten(1) @ inverse)
    fit = torch.cat(fits)
    at_line, at_sample = lines[chosen // len(samples)], samples[chosen % len(samples)]
    return at_line, at_sample, fit, _unseen(factor, cells, at_line, at_sample, fit)


def _unseen(factor: Factor, cells: Cells, at_line: Any, at_sample: Any, fit: Any) -> float:
    """The relative error of the expansion at lines, samples and cells it was not chosen on."""
    import torch

    g, (count, nx) = torch.Generator().manual_seed(1), factor.k.shape[:2]
    device = factor.k.device
    lines, samples, picked = (
        torch.randint(n, (size,), generator=g).to(device)
        for n, size in ((count, 64), (nx, 16), (cells.t2_s.numel(), _CELLS))
    )
    few = cells.take(picked)
    want = factor.at(lines, samples, few).flatten(0, 1).flatten(1)
    pairs = zip(at_line.split(1), at_sample.split(1), strict=True)
    basis = torch.cat([factor.at(i, j, few).flatten()[None] for i, j in pairs])
    rows = (lines[:, None] * nx + samples).flatten()
    with exact_products(fit):
        return float((fit[rows] @ basis - want).norm() / want.norm().clamp_min(1e-30))


def _moved(
    a: dict, scanner: Any, errors: Any, seq: Any, fields: tuple, grid: tuple, magnetised: Any, on: Any
) -> Any:  # fmt: skip
    """The poses of ``Factor``: the coils, B0 and B1 stay with the scanner, so a cell reads them where
    it lies at each excitation."""
    import numpy as np
    import torch

    moves, of_excitation = scanner_errors.poses(errors.motion, seq)
    if not moves:
        return None
    coils, b0, b1 = fields
    shaded = isinstance(scanner.b1_scale, torch.Tensor)
    volumes = torch.cat([torch.view_as_real(coils).movedim(-1, 1).flatten(0, 1), b0[None]])
    volumes = torch.cat([volumes, b1[None]]) if shaded else volumes

    def seen(where: Any, cells: Cells) -> tuple[Any, Any, Any]:
        out = scanner_errors.field_at(volumes, where * 1e3, grid)
        parts = out[:, : 2 * len(coils)].unflatten(1, (-1, 2)).movedim(2, -1).contiguous()
        size = magnetised(cells.tissue, out[:, -1]) if shaded else cells.amplitude
        return out[:, 2 * len(coils)], size, torch.view_as_complex(parts)

    rot, shift = (on(np.stack([m[i] for m in moves])) for i in (0, 1))
    return rot, shift * 1e-3, on(np.asarray(of_excitation)[a["excitations"]]).long(), seen


def cells_at(
    a: dict, layers: Sequence[Any], index: Any, fields: tuple[Any, Any], *, matrix: tuple[int, int],
    z_mm: Sequence[float], scales: Any, t2_prime: Any, adc_known: bool, ideal_spoiling: bool,
    checks: list, train: bool = False,
) -> tuple[Cells, Any]:  # fmt: skip
    """The occupied cells at the flat ``index`` of the stack, and what gives their echo amplitude of
    ``(tissue, B1 scale)``: that scale itself for a ``train``, whose echoes differ from line to line. ``fields`` is
    ``(b0, b1)`` over the layers."""
    import numpy as np
    import torch

    from spectramr_io.scanner_fields import positions

    (b0, b1), first = fields, layers[0]
    count, (h, w), device = len(layers), first.pd.shape, first.pd.device

    def on(values: Any) -> Any:
        return torch.as_tensor(np.asarray(values), device=device)

    def occupied(name: str) -> Any:
        return torch.stack([getattr(m, name) for m in layers]).flatten()[index]

    flat = positions((h, w), matrix, first.fov_mm, device=device)[:, None].repeat(1, count, 1, 1)
    flat[2] = on(np.asarray(z_mm, dtype=np.float64))[:, None, None]
    tissue = torch.stack([occupied(n) for n in ("t1_ms", "t2_ms", "pd", "adc")])
    layer = index // (h * w)
    flips = [on(np.asarray([row[i] for row in scales], dtype=np.float64)) for i in (0, 1)]

    def magnetised(values: Any, scale_b1: Any) -> Any:
        if train:
            return scale_b1.double()
        t1, t2, density, adc, *factors = values
        maps = SimpleNamespace(t1_ms=t1, t2_ms=t2, pd=density, adc=adc)
        return echo_amplitude(a, maps, scale_b1, factors, adc_known, ideal_spoiling, checks)

    tissue = torch.stack([*tissue.double(), *(f[layer] for f in flips)])
    cells = Cells(
        where=flat.flatten(1)[:, index] * 1e-3,
        t2_s=occupied("t2_ms").double() * 1e-3,
        ppm_hz=occupied("ppm").double() * (GAMMA_MHZ_T * float(first.field_t)),
        t2_prime_s=None if t2_prime is None else t2_prime.flatten()[index].double() * 1e-3,
        amplitude=magnetised(tissue, b1.flatten()[index]),
        b0_hz=b0.flatten()[index].double(),
        tissue=tissue,
    )
    return cells, magnetised


def returned(k: Any, cell_m: Any, layer_m: float, weight: float) -> Any:
    """What a cell of ``cell_m`` ``(x, y)`` in a layer ``layer_m`` thick returns at ``k``
    ``(..., 3)``, as in the sequence engine."""
    import torch

    inside = ((k[..., :2] * cell_m).abs() <= 0.5 * (1.0 + 1e-9)).all(-1)
    return torch.sinc(k[..., 2] * layer_m) * inside * weight


def played_kspace(
    seq: Any,
    a: dict,
    layers: Sequence[Any],
    fields: tuple[Any, Any, Any],
    scanner: Any,
    *,
    matrix: tuple[int, int],
    z_mm: Sequence[float],
    layer_mm: float,
    weight: float,
    scales: Any,
    t2_prime: Any,
    adc_known: bool,
    ideal_spoiling: bool,
    amplitude: Any = None,
) -> tuple[Any, int, float]:
    """``((coil, line, nx) k-space, transforms, relative error of the expansion)``; the arguments are
    those of ``scanner_at_rest.at_rest``, ``amplitude`` the echoes of a fast spin echo."""
    import numpy as np
    import torch

    coils, b0, b1 = fields
    errors, first = scanner.errors or scanner_errors.ScannerErrors(), layers[0]
    device = coils.device
    count, h, w = shape = tuple(coils.shape[1:])
    (ny, nx), os = matrix, w // matrix[1]
    step = [layer_mm, first.fov_mm[0] / h, first.fov_mm[1] / w]
    if count > 1 and not np.allclose(np.diff(z_mm), layer_mm):
        raise ValueError("closed form: the layers are not contiguous")

    def on(values: Any) -> Any:
        return torch.as_tensor(np.asarray(values), device=device)

    pd = torch.stack([m.pd for m in layers]).flatten()
    index = torch.nonzero(pd > 0).flatten()
    if not index.numel():
        return coils.new_zeros((len(coils), len(a["ky"]), nx)), 0, 0.0

    checks: list = []
    cells, magnetised = cells_at(
        a, layers, index, (b0, b1), matrix=matrix, z_mm=z_mm, scales=scales, t2_prime=t2_prime,
        adc_known=adc_known, ideal_spoiling=ideal_spoiling, checks=checks, train=amplitude is not None,
    )  # fmt: skip
    trains = None
    if amplitude is None:
        k, maxwell = _played(seq, a, errors, scanner, on)
        shift, common = line_terms(seq, a, errors, scanner)
    else:
        for i, m in enumerate(layers):  # the checks of the scan at rest
            amplitude(i, m, b1[i])
        trains = Trains(seq, a, errors, scanner.field_t, adc_known, on)
        k, maxwell, shift, common = trains.k, None, None, None
    if shift is not None:
        if maxwell is not None:
            raise refuse("eddy_cross with concomitant fields is not in it")
        k = k + on(shift)
    bend = errors.gradient_nonlinearity
    if bend is not None and a.get("spin_echo"):
        raise refuse("the gradient nonlinearity of a spin echo, which changes its b, is not in it")
    bent = None
    if bend is not None and not bend.linear():

        def bent(where: Any) -> Any:
            at = where.movedim(-2, 0)
            return bend.block(at.flatten(1) * 1e3)[:3].reshape(at.shape).movedim(0, -2)

    grid = (os, matrix, first.fov_mm, 1, count, layer_mm, z_mm[0] + layer_mm * (count // 2))
    moved = _moved(a, scanner, errors, seq, fields, grid, magnetised, on)
    factor = Factor(k, on(a["t"]), on(a["dephasing"]), poses=moved, bend=bent, maxwell=maxwell, trains=trains)
    at_line, at_sample, weights, error = _expansion(factor, cells)
    if trains is not None:  # by shot, whose echoes are kept
        order = torch.argsort(at_line, stable=True)
        at_line, at_sample, weights = at_line[order], at_sample[order], weights[:, order]

    seen = k
    turns = -on(a["phase"])[:, None] / (2.0 * math.pi)
    if common is not None:
        turns = turns + on(common)
    if moved is not None:
        rot, shift, pose = moved[0], moved[1], moved[2]
        seen = k @ rot[pose]  # R^T k
        turns = turns + (k @ shift[pose][:, :, None])[..., 0]
    cell_m = [v * 1e-3 for v in step]
    per_cell = torch.stack([seen[..., 2 - i] * cell_m[i] for i in range(3)])
    centre = [-z_mm[0] / layer_mm, *((n // 2 + 0.5) * os - 0.5 for n in matrix)]
    points = points_of(per_cell, shape, tuple(centre))
    out = coils.new_zeros((len(coils), k[..., 0].numel()))
    rest = None if moved is not None else coils.flatten(1)[:, index]
    many = max(1, _VOLUMES // len(coils))
    for some in torch.arange(len(at_line)).split(many):
        volume = coils.new_zeros((len(some), len(coils), pd.numel()))
        for i, n in enumerate(some.tolist()):
            row = factor.at(at_line[n : n + 1], at_sample[n : n + 1], cells)[0, 0]
            volume[i, :, index] = row if rest is None else row * rest
        terms = points.forward(volume.flatten(0, 1).view(-1, *shape)).unflatten(0, (len(some), -1))
        with exact_products(terms):
            out += torch.einsum("ncm,mn->cm", terms, weights[:, some.to(device)])
    if checks:
        refuse_unsteady(checks)
    # Cells turn with the object, so in its frame.
    size = returned(seen, on(cell_m[:0:-1]), cell_m[0], weight / (os * os * math.sqrt(ny * nx)))
    angle = -2.0 * math.pi * (turns - turns.round())
    out = out * torch.polar(size.abs(), angle + math.pi * (size < 0)).to(torch.complex64).flatten()
    return out.view(len(coils), *k.shape[:2]), len(at_line), error
