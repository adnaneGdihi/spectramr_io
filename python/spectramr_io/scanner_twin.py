"""The scanner twin: a played spin-echo sequence through tissue maps, on the maps' device.

``scan`` takes any object with the fields of ``TissueMaps`` (``t1_ms``, ``t2_ms``, ``pd``,
``adc``, ``ppm`` float32 ``(ny * os, nx * os)`` tensors, ``adc_known``, ``field_t``, ``fov_mm``,
``slice_mm``). The result is SIMULATED data and supports no statement about a real scanner.

``S_l = PD |Mz_l sin a| sin^2(r/2) exp(-TE/T2) exp(-b_l ADC)`` with flip angles scaled by B1;
k-space is ``(coil, line, nx)`` centred, sign ``exp(-2 pi i k.r)``. Noise per coil, sample and
component has standard deviation ``1 / (snr0 (field_t / 3) V sqrt(T_acq))``; ``snr0`` and the
linear field dependence are assumptions. Not modelled: slice profile, motion, T2*, eddy currents,
gradient delay, concomitant fields, magnetisation transfer, exchange, perfusion, anisotropic
diffusion, flow, coil coupling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spectramr_io import dispatch
from spectramr_io.pulseq import PulseqSequence

__all__ = ["Scan", "ScannerCondition", "scan"]

#: The op's row in ``coverage.TENSOR_OPS``.
SCAN = "scanner_twin:scan"


@dataclass(frozen=True)
class ScannerCondition:
    """One scanner. ``coil_seed=None`` gives uniform coil maps; ``b0_hz`` and ``b1_scale`` are
    scalars or tensors on the object grid."""

    field_t: float
    n_coils: int = 4
    coil_seed: int | None = field(kw_only=True)
    b0_hz: Any = 0.0
    b1_scale: Any = 1.0
    snr0: float = 12.0


@dataclass(frozen=True)
class Scan:
    """``kspace`` ``(coil, n_lines, nx)`` complex64, ``line_index`` ``(n_lines,)`` int64,
    ``coil_maps`` ``(coil, ny, nx)`` complex64, all on the maps' device. ``b_value`` (s/mm^2),
    ``b_tensor`` and ``tr_ms`` are those of the line nearest ky = 0."""

    kspace: Any
    line_index: Any
    coil_maps: Any
    te_ms: float
    tr_ms: float
    b_value: float
    b_tensor: Any
    noise_std: float
    method: str
    simulated: bool = True


def _seed(name: str, v: int | None) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**64:
        raise ValueError(f"{name} must be an int in [0, 2**64) or None, got {v!r}")
    return v


def _map(name: str, t: Any, shape: Any) -> Any:
    import torch

    if not isinstance(t, torch.Tensor):
        raise TypeError(f"scan: {name} must be a tensor, got {type(t).__name__}")
    if t.dtype != torch.float32 or t.ndim != 2 or (shape is not None and t.shape != shape):
        raise ValueError(
            f"scan: {name} must be float32 {tuple(shape) if shape else '(y, x)'}, "
            f"got {t.dtype} {tuple(t.shape)}"
        )
    return t


def scan(
    seq: PulseqSequence,
    maps: Any,
    scanner: ScannerCondition,
    *,
    noise_seed: int | None,
    method: str = "auto",
    threads: int | None = None,
) -> Scan:
    """Scan ``maps`` with ``seq`` on ``scanner``. ``noise_seed=None`` adds no noise. The maps'
    device picks the backend; nothing is copied to the host for a CUDA scan."""
    import torch

    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    if float(scanner.field_t) != float(maps.field_t):
        raise ValueError(
            f"scan: scanner.field_t {scanner.field_t} differs from maps.field_t {maps.field_t}"
        )
    pd = _map("pd", maps.pd, None)
    shape = pd.shape
    tensors = [_map(n, getattr(maps, n), shape) for n in ("t1_ms", "t2_ms")] + [pd]
    tensors += [_map(n, getattr(maps, n), shape) for n in ("adc", "ppm")]
    for name, value in (("b0_hz", scanner.b0_hz), ("b1_scale", scanner.b1_scale)):
        if isinstance(value, torch.Tensor):
            tensors.append(_map(name, value, shape))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            tensors.append(torch.full(shape, float(value), dtype=torch.float32, device=pd.device))
        else:
            raise TypeError(f"scan: {name} must be a number or a tensor, got {value!r}")
    fov = (float(maps.fov_mm[0]), float(maps.fov_mm[1]))
    out = dispatch.op(
        SCAN,
        *tensors,
        native_seq=seq.native,
        fov_mm=fov,
        slice_mm=float(maps.slice_mm),
        field_t=float(maps.field_t),
        adc_known=bool(maps.adc_known),
        snr0=float(scanner.snr0),
        n_coils=int(scanner.n_coils),
        coil_seed=_seed("coil_seed", scanner.coil_seed),
        noise_seed=_seed("noise_seed", noise_seed),
        method=method,
        threads=threads,
    )
    return Scan(**out)
