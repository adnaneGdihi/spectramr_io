"""The entries of the ``window:*`` ops of ``coverage.TENSOR_OPS``: one adapter per backend.

``dispatch.op`` calls ``entry(*tensors, **kw)`` and, on CUDA, adds ``frame=(ordinal, stream)``.
:mod:`spectramr_io.window` validates and plans; an entry allocates on the input's device and calls
the native kernel, which on CUDA never synchronises.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native


def _bytes(t: Any) -> Any:
    import torch

    return t.reshape(-1).view(torch.uint8).numpy()


def _gather(x: Any, b: int, c: int, roi: list[int], count: int) -> Any:
    import torch

    return torch.empty((count * b, c, *roi), dtype=x.dtype, device=x.device)


def extract_cpu(
    x: Any, *, b: int, c: int, size: list[int], roi: list[int], overlap: float, first: int,
    count: int, threads: int | None = None,
) -> Any:  # fmt: skip
    out = _gather(x, b, c, roi, count)
    args = (x.element_size(), b, c, size, roi, overlap, first, count)
    _native.window_extract_into(_bytes(x), _bytes(out), *args, threads=threads)
    return out


def extract_cuda(
    x: Any, *, b: int, c: int, size: list[int], roi: list[int], overlap: float, first: int,
    count: int, frame: tuple[int, int], threads: int | None = None,
) -> Any:  # fmt: skip
    from spectramr_io import gpu

    gpu.init()
    out = _gather(x, b, c, roi, count)
    args = (x.element_size(), b, c, size, roi, overlap, first, count)
    _native.gpu_window_extract(*frame, x.data_ptr(), out.data_ptr(), *args)
    return out


def weight_cpu(*, where: Any, roi: list[int], mode: str) -> Any:
    import torch

    out = torch.empty(roi, dtype=torch.float32, device=where)
    _native.window_weight_into(out.numpy(), roi, mode)
    return out


def weight_cuda(*, where: Any, roi: list[int], mode: str, frame: tuple[int, int]) -> Any:
    import torch

    from spectramr_io import gpu

    gpu.init()
    out = torch.empty(roi, dtype=torch.float32, device=where)
    _native.gpu_window_weight(*frame, out.data_ptr(), roi, mode)
    return out


def accumulate_cpu(acc: Any, pred: Any, weights: Any, *, geo: tuple, threads: int | None = None) -> Any:
    _native.window_accumulate_into(acc.numpy(), pred.numpy(), weights.numpy(), *geo, threads=threads)
    return acc


def accumulate_cuda(
    acc: Any, pred: Any, weights: Any, *, geo: tuple, frame: tuple[int, int],
    threads: int | None = None,
) -> Any:  # fmt: skip
    from spectramr_io import gpu

    gpu.init()
    _native.gpu_window_accumulate(
        *frame, acc.data_ptr(), pred.data_ptr(), weights.data_ptr(),
        str(acc.dtype), str(pred.dtype), *geo,
    )  # fmt: skip
    return acc


def finish_cpu(
    acc: Any, weights: Any, *, size: list[int], roi: list[int], overlap: float, b: int, c: int,
    threads: int | None = None,
) -> Any:  # fmt: skip
    _native.window_finish_into(acc.numpy(), weights.numpy(), size, roi, overlap, threads=threads)
    return acc


def finish_cuda(
    acc: Any, weights: Any, *, size: list[int], roi: list[int], overlap: float, b: int, c: int,
    frame: tuple[int, int], threads: int | None = None,
) -> Any:  # fmt: skip
    from spectramr_io import gpu

    gpu.init()
    _native.gpu_window_finish(
        *frame, acc.data_ptr(), weights.data_ptr(), str(acc.dtype), b * c, size, roi, overlap,
    )  # fmt: skip
    return acc
