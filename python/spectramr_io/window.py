"""Sliding-window inference around a torch predictor, on the tensor's device.

``sliding_window_inference`` and ``sliding_window_inference_2d`` reproduce
``spectramr.infrastructure.inference.sliding_window``: the input is padded at the end of each axis
until the last window ends on the padded edge (mirrored when every pad is shorter than its axis,
else replicated), cut into overlapping ``roi_size`` windows at stride ``max(1, int(p * (1 -
overlap)))``, each batch of windows goes through ``predictor`` under ``torch.no_grad()``, and the
predictions are blended back with a Gaussian (sigma ``p / 8``) or constant weight and divided by
the summed weight. The model call stays in torch; the two halves around it are this library's:

* ``extract`` gathers windows ``first .. first + count`` into one ``(count * B, C, *roi)`` batch,
  window-major, without materialising the pad;
* ``weight`` is the window weight; ``accumulate`` blends one batch of predictions into the
  ``(B, C_out, *size)`` accumulator and ``finish`` divides it, in place.

The tensor's device picks the backend: a CPU tensor runs the host kernels (threads), a CUDA tensor
the device kernels on its current stream, which never synchronise and never copy the volume to the
host. Any other device, or a CUDA tensor on a build without ``--features cuda``, raises; nothing
falls back. ``record=`` receives the backend that ran and the window plan; ``threads=`` sets the
host kernels' thread count for the call (the library's count when omitted; ignored on CUDA).

Differences from the owner, each pinned by ``tests/test_window.py``:

* values: every voxel sums its windows in the owner's order with the owner's arithmetic, so the
  stitch is bitwise given the same weight. The host Gaussian calls libm's ``expf`` where torch's
  CPU kernel calls Sleef's (at most 1 ulp per axis); the CUDA one is torch's CUDA formula;
* ``mode`` other than ``"gaussian"``/``"constant"``, an ``overlap`` outside ``[0, 1)``,
  ``sw_batch_size < 1``, a prediction of the wrong shape or device, bfloat16 predictions (the
  P100/V100 targets have no bfloat16 arithmetic) and a non-float32 default dtype raise where the
  owner degrades, crashes later or follows them;
* float16 predictions (``torch.autocast``) take the owner's promotions: in 3-D the buffer is
  float16, each ``+=`` a float32 product and add rounded to float16, and the division by the
  float32 count returns float32; in 2-D the buffer is float32. ``finish`` therefore returns a new
  float32 tensor for a float16 accumulator (the widening is exact) and divides in place otherwise;
* the result is a contiguous tensor (the owner returns a view of its padded buffer), and the
  predictor is called as given: production wraps it in ``partial_views`` before passing it, as the
  owner's ``_partial_view`` does, since this library does not import spectraMR.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from spectramr_io import _native

__all__ = [
    "accumulate",
    "backend",
    "extract",
    "finish",
    "plan",
    "sliding_window_inference",
    "sliding_window_inference_2d",
    "weight",
]


def backend(x: Any) -> str:
    """The backend ``x``'s device selects (``"cpu"`` or ``"cuda"``); any other device raises."""
    kind = x.device.type
    if kind == "cuda":
        from spectramr_io import gpu

        gpu.init()
    elif kind != "cpu":
        raise NotImplementedError(f"sliding windows run on cpu and cuda tensors, not {kind}")
    return kind


def plan(size: Sequence[int], roi_size: Sequence[int], overlap: float) -> dict[str, Any]:
    """The owner's window placement: ``stride``, ``padded``, ``counts``, ``edge``, ``windows``."""
    return dict(
        _native.window_plan([int(n) for n in size], [int(p) for p in roi_size], float(overlap))
    )


def _bytes(t: Any) -> Any:
    import torch

    return t.reshape(-1).view(torch.uint8).numpy()


def _stream(t: Any) -> tuple[int, int]:
    import torch

    return t.device.index, torch.cuda.current_stream(t.device).cuda_stream


def _geometry(x: Any, roi_size: Sequence[int], name: str) -> tuple[int, int, list[int], list[int]]:
    roi = [int(p) for p in roi_size]
    if x.dim() != len(roi) + 2:
        raise ValueError(
            f"{name} must be (B, C, *spatial) with {len(roi)} spatial dims, got {tuple(x.shape)}"
        )
    return int(x.shape[0]), int(x.shape[1]), [int(n) for n in x.shape[2:]], roi


def _same_device(name: str, t: Any, device: Any) -> None:
    if t.device != device:
        raise ValueError(f"{name} is on {t.device}, the accumulator on {device}; nothing is moved")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _disjoint(a: Any, b: Any, what: str) -> None:
    lo, hi = a.data_ptr(), a.data_ptr() + a.numel() * a.element_size()
    if b.data_ptr() < hi and lo < b.data_ptr() + b.numel() * b.element_size():
        raise ValueError(f"{what} overlap; the kernel writes one while it reads the other")


def extract(
    x: Any,
    roi_size: Sequence[int],
    overlap: float,
    first: int = 0,
    count: int | None = None,
    *,
    threads: int | None = None,
) -> Any:
    """Windows ``first .. first + count`` of ``x`` ``(B, C, *size)`` as ``(count * B, C, *roi)``."""

    b, c, size, roi = _geometry(x, roi_size, "x")
    n = plan(size, roi, overlap)["windows"]
    count = n - first if count is None else int(count)
    kind = backend(x)
    x = x.detach().contiguous()
    xb = _bytes(x) if kind == "cpu" else None
    return _extract_into(x, xb, kind, b, c, size, roi, float(overlap), int(first), count, threads)


def _extract_into(
    x: Any,
    xb: Any,
    kind: str,
    b: int,
    c: int,
    size: list[int],
    roi: list[int],
    overlap: float,
    first: int,
    count: int,
    threads: int | None,
) -> Any:
    """``extract`` past its checks: ``x`` contiguous on its backend, ``xb`` its bytes on CPU."""
    import torch

    out = torch.empty((count * b, c, *roi), dtype=x.dtype, device=x.device)
    args = (x.element_size(), b, c, size, roi, overlap, first, count)
    if kind == "cpu":
        _native.window_extract_into(xb, _bytes(out), *args, threads=threads)
    else:
        _native.gpu_window_extract(*_stream(x), x.data_ptr(), out.data_ptr(), *args)
    return out


def weight(roi_size: Sequence[int], mode: str = "gaussian", device: Any = "cpu") -> Any:
    """The float32 ``roi_size`` window weight on ``device``; ``mode`` is gaussian or constant."""
    import torch

    roi = [int(p) for p in roi_size]
    out = torch.empty(roi, dtype=torch.float32, device=device)
    if backend(out) == "cpu":
        _native.window_weight_into(out.numpy(), roi, mode)
    else:
        _native.gpu_window_weight(*_stream(out), out.data_ptr(), roi, mode)
    return out


def accumulate(
    acc: Any,
    pred: Any,
    weights: Any,
    roi_size: Sequence[int],
    overlap: float,
    first: int,
    *,
    threads: int | None = None,
) -> None:
    """Blend ``pred`` (``(count * B, C, *roi)``, windows ``first ..``) into ``acc``."""
    import torch

    b, c, size, roi = _geometry(acc, roi_size, "acc")
    kind = backend(acc)
    _same_device("acc", acc, acc.device)
    _same_device("weight", weights, acc.device)
    if weights.dtype != torch.float32 or list(weights.shape) != roi:
        raise ValueError(f"weight must be float32 {roi}, got {weights.dtype} {list(weights.shape)}")
    pred, count = _checked_pred(acc, pred, b, c, roi, None)
    _native.window_check_pair(str(acc.dtype), str(pred.dtype))
    geo = (b, c, size, roi, float(overlap), int(first), count)
    an, wn = (acc.numpy(), weights.numpy()) if kind == "cpu" else (None, None)
    _accumulate_into(acc, an, pred, weights, wn, kind, geo, threads)


def _checked_pred(
    acc: Any, pred: Any, b: int, c: int, roi: list[int], want: int | None
) -> tuple[Any, int]:
    """``pred`` contiguous, on ``acc``'s device, apart from it, shaped for ``want`` windows (any
    whole number when ``None``); returns it and its window count."""
    pred = pred.detach().contiguous()
    _same_device("pred", pred, acc.device)
    count = (pred.shape[0] // b if b else 0) if want is None else want
    if tuple(pred.shape) != (count * b, c, *roi):
        raise ValueError(
            f"the predictor returned {tuple(pred.shape)} for {count} windows of a batch of {b}: "
            f"expected {(count * b, c, *roi)} (window-major, the window's shape, {c} channels)"
        )
    _disjoint(acc, pred, "acc and pred")
    return pred, count


def _accumulate_into(
    acc: Any, an: Any, pred: Any, weights: Any, wn: Any, kind: str, geo: tuple, threads: int | None
) -> None:
    """``accumulate`` past its checks: ``an``/``wn`` are the CPU numpy views of acc and weight."""
    if kind == "cpu":
        _native.window_accumulate_into(an, pred.numpy(), wn, *geo, threads=threads)
    else:
        _native.gpu_window_accumulate(
            *_stream(acc), acc.data_ptr(), pred.data_ptr(), weights.data_ptr(),
            str(acc.dtype), str(pred.dtype), *geo,
        )  # fmt: skip


def finish(
    acc: Any, weights: Any, roi_size: Sequence[int], overlap: float, *, threads: int | None = None
) -> Any:
    """``acc / max(summed weight, 1e-8)``: in place, except a float16 ``acc``, which the owner's
    promotion divides into a new float32 tensor. Returns the result."""
    import torch

    b, c, size, roi = _geometry(acc, roi_size, "acc")
    if acc.dtype == torch.float16:
        acc = acc.to(torch.float32)
    kind = backend(acc)
    _same_device("acc", acc, acc.device)
    _same_device("weight", weights, acc.device)
    if kind == "cpu":
        _native.window_finish_into(
            acc.numpy(), weights.numpy(), size, roi, float(overlap), threads=threads
        )
    else:
        _native.gpu_window_finish(
            *_stream(acc), acc.data_ptr(), weights.data_ptr(), str(acc.dtype), b * c, size, roi,
            float(overlap),
        )  # fmt: skip
    return acc


def _default_float32() -> None:
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise NotImplementedError(
            f"the owner's buffers follow torch's default dtype ({torch.get_default_dtype()}); "
            "only the float32 default is ported"
        )


def _run(
    inputs: Any,
    roi: list[int],
    predictor: Callable[[Any], Any],
    per_call: int,
    overlap: float,
    mode: str,
    acc_dtype: Any,
    record: dict | None,
    threads: int | None,
) -> Any:
    import torch

    _default_float32()
    if per_call < 1:
        raise ValueError(f"sw_batch_size must be at least 1, got {per_call}")
    b, _, size, roi = _geometry(inputs, roi, "inputs")
    p = plan(size, roi, overlap)
    kind = backend(inputs)
    w = weight(roi, mode, inputs.device)
    # The input is checked and viewed once per call rather than once per window.
    x = inputs.detach().contiguous()
    xb = _bytes(x) if kind == "cpu" else None
    acc = None
    for first in range(0, p["windows"], per_call):
        count = min(per_call, p["windows"] - first)
        patches = _extract_into(
            x, xb, kind, b, x.shape[1], size, roi, float(overlap), first, count, threads
        )
        with torch.no_grad():
            pred = predictor(patches)
        if acc is None:
            dtype = pred.dtype if acc_dtype is None else acc_dtype
            acc = torch.zeros((b, pred.shape[1], *size), dtype=dtype, device=inputs.device)
            pairs: set = set()
        pred, _ = _checked_pred(acc, pred, b, acc.shape[1], roi, count)
        if pred.dtype not in pairs:
            _native.window_check_pair(str(acc.dtype), str(pred.dtype))
            pairs.add(pred.dtype)
            an, wn = (acc.numpy(), w.numpy()) if kind == "cpu" else (None, None)
        geo = (b, acc.shape[1], size, roi, float(overlap), first, count)
        _accumulate_into(acc, an, pred, w, wn, kind, geo, threads)
    if record is not None:
        record.update(backend=kind, **{k: p[k] for k in ("windows", "stride", "padded", "edge")})
    return finish(acc, w, roi, overlap, threads=threads)


def sliding_window_inference(
    inputs: Any,
    roi_size: Sequence[int],
    predictor: Callable[[Any], Any],
    sw_batch_size: int = 1,
    overlap: float = 0.25,
    mode: str = "gaussian",
    *,
    record: dict | None = None,
    threads: int | None = None,
) -> Any:
    """The owner's 3-D inference: ``(B, C, D, H, W)`` in, ``(B, C_out, D, H, W)`` in the
    prediction's dtype out (float32 for float16); ``sw_batch_size`` windows per call."""
    roi = [int(p) for p in roi_size]
    if len(roi) != 3:
        raise ValueError(f"roi_size must have 3 dims, got {roi}")
    return _run(inputs, roi, predictor, int(sw_batch_size), overlap, mode, None, record, threads)


def sliding_window_inference_2d(
    inputs: Any,
    roi_size: Sequence[int],
    predictor: Callable[[Any], Any],
    overlap: float = 0.25,
    mode: str = "gaussian",
    *,
    record: dict | None = None,
    threads: int | None = None,
) -> Any:
    """The owner's 2-D inference: ``(B, C, H, W)`` in, float32 ``(B, C_out, H, W)`` out, one
    window per predictor call."""
    import torch

    roi = [int(p) for p in roi_size]
    if len(roi) != 2:
        raise ValueError(f"roi_size must have 2 dims, got {roi}")
    return _run(inputs, roi, predictor, 1, overlap, mode, torch.float32, record, threads)
