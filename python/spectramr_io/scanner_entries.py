"""The entries of the ``scanner_twin:scan`` op of ``coverage.TENSOR_OPS``: the seven object maps
in, the fields of ``Scan`` out. The CPU entry runs ``kernels/scanner_twin``; the CUDA entry runs
the NVRTC kernels on torch's stream. On CUDA the plan tables and coil maps, which come from the
sequence and the seeds, are built on the host and uploaded; the maps are never read back. The one
device-to-host read is the two-int status of the signal kernel (the line spread and the error
flags), which the method choice and the refusals need."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.dispatch import resolved


def _plan(shape: Any, kw: dict) -> tuple[Any, dict]:
    plan = _native.scanner_plan(
        kw["native_seq"], tuple(shape), kw["fov_mm"], kw["slice_mm"], kw["field_t"],
        kw["adc_known"], kw["snr0"], kw["noise_crossover_t"],
    )  # fmt: skip
    return plan, plan.info()


def _result(info: dict, kspace: Any, line_index: Any, coil_maps: Any, method: str) -> dict:
    keys = ("te_ms", "tr_ms", "b_value", "b_tensor", "noise_std")
    return {
        "kspace": kspace,
        "line_index": line_index,
        "coil_maps": coil_maps,
        "method": method,
        **{k: info[k] for k in keys},
    }


#: Seeded coil maps on the object grid and at the pixel centres: a preset's coils do not change.
_COILS: dict[tuple, tuple[Any, Any]] = {}


def _pixels(coils: Any, os: int) -> Any:
    """Given coil maps at the pixel centres: the mean of each pixel's cells."""
    import torch

    parts = torch.view_as_real(coils).movedim(-1, 0)
    pooled = torch.nn.functional.avg_pool2d(parts, os)
    return torch.view_as_complex(pooled.movedim(0, -1).contiguous())


def scan_cpu(*maps: Any, **kw: Any) -> dict:
    import torch

    arrays = [resolved(t.detach().contiguous()).numpy() for t in maps]
    plan, info = _plan(arrays[0].shape, kw)
    threads, seed, coil_seed = kw["threads"], kw["noise_seed"], kw["coil_seed"]
    given = kw["coils"]
    if given is None:
        coils = plan.coil_maps(kw["n_coils"], coil_seed, True, threads)
        pixel = torch.from_numpy(plan.coil_maps(kw["n_coils"], coil_seed, False, threads))
    else:
        given = resolved(given.detach().contiguous())
        coils, pixel = given.numpy(), _pixels(given, info["oversample"])
    shape = (kw["n_coils"], len(info["line_index"]), info["matrix"][1])
    out = np.empty(shape, dtype=np.complex64)
    spread = kw.get("spread")
    if spread is not None:
        spread = resolved(spread.detach().contiguous()).numpy()
    tensor = kw.get("tensor")
    if tensor is not None:
        tensor = resolved(tensor.detach()).numpy()
    method = plan.scan_cpu(arrays, coils, out, kw["method"], seed, threads, spread, tensor)
    return _result(
        info,
        torch.from_numpy(out),
        torch.from_numpy(info["line_index"]),
        pixel,
        method,
    )


def scan_cuda(*maps: Any, frame: tuple[int, int], **kw: Any) -> dict:
    import torch

    from spectramr_io import gpu

    gpu.init()
    maps = [resolved(t.detach().contiguous()) for t in maps]
    device = maps[0].device
    plan, info = _plan(maps[0].shape, kw)
    n_coils, coil_seed = kw["n_coils"], kw["coil_seed"]

    def up(a: np.ndarray) -> Any:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=False)

    cells, lines = maps[0].numel(), len(info["line_index"])
    _, nx = info["matrix"]
    given = kw["coils"]
    if given is None:
        key = (
            tuple(maps[0].shape), tuple(info["matrix"]), tuple(kw["fov_mm"]), kw["slice_mm"],
            n_coils, coil_seed, str(device),
        )  # fmt: skip
        if key not in _COILS:
            if len(_COILS) >= 16:
                _COILS.clear()
            _COILS[key] = tuple(
                up(plan.coil_maps(n_coils, coil_seed, fine, None)) for fine in (True, False)
            )
        # The kernels read the first; the caller gets its own copy of the second.
        coils, pixel = _COILS[key][0], _COILS[key][1].clone()
    else:
        coils = resolved(given.detach().contiguous())
        pixel = _pixels(coils, info["oversample"])
    reps, table = up(info["repetitions"]), up(info["lines"])
    signal = torch.empty((cells, lines), dtype=torch.float32, device=device)
    status = torch.zeros(2, dtype=torch.int32, device=device)
    tensor = kw.get("tensor")
    if tensor is not None:
        tensor = (up(info["b_lines"]), resolved(tensor.detach()))
    _native.gpu_scanner_signal(plan, *frame, reps, table, maps, signal, status, tensor)
    bits, flags = status.tolist()
    if flags:
        what = (
            "a non-finite value or a negative pd" if flags & 1 else "pd > 0 but t1_ms or t2_ms <= 0"
        )
        raise ValueError(f"scan: a cell holds {what}")
    method = plan.resolve_method(kw["method"], struct.unpack("f", struct.pack("i", bits))[0])
    rows = up(info["line_index"])
    scratch = torch.empty((maps[0].shape[0], n_coils, nx), dtype=torch.complex64, device=device)
    out = torch.empty((n_coils, lines, nx), dtype=torch.complex64, device=device)
    _, t2, _, _, ppm, b0, _ = maps
    spread = kw.get("spread")
    if spread is not None:
        spread = resolved(spread.detach().contiguous())
    _native.gpu_scanner_kspace(
        plan, *frame, method, n_coils, signal, t2, ppm, b0, coils, rows, scratch, out, spread
    )
    if kw["noise_seed"] is not None:
        passes = up(info["passes"])
        _native.gpu_scanner_noise(plan, *frame, kw["noise_seed"], n_coils, rows, passes, out)
    return _result(info, out, rows, pixel, method)
