"""The entries of ``coverage.TENSOR_OPS``: tensors in, tensors out, one signature per backend.

``dispatch.op`` calls ``entry(*tensors, **kw)`` and, on CUDA, adds ``frame=(ordinal, stream)``.
The ``_native`` entries of these ops take byte views or raw device pointers, so each backend here
adapts one op: it allocates the output on the input's device and calls the native entry. A CUDA
entry never touches the host beyond what its op documents.
"""

from __future__ import annotations

from math import prod
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.dispatch import resolved


def _bytes(t: Any) -> np.ndarray:
    """The byte view of an input (a row-major copy when ``t`` is strided) or of a fresh output."""
    import torch

    return resolved(t.contiguous()).reshape(-1).view(torch.uint8).numpy()


def _out(x: Any, lead: Any, shape: Any, perm: Any) -> Any:
    import torch

    return torch.empty((*lead, *(shape[p] for p in perm)), dtype=x.dtype, device=x.device)


def reorient_cpu(x: Any, *, lead: Any, shape: Any, perm: Any, flips: Any) -> Any:
    out = _out(x, lead, shape, perm)
    _native.reorient_cpu(
        _bytes(x), _bytes(out), x.element_size(), prod(lead), shape, perm, flips
    )  # fmt: skip
    return out


def reorient_cuda(
    x: Any, *, lead: Any, shape: Any, perm: Any, flips: Any, frame: tuple[int, int]
) -> Any:
    from spectramr_io import gpu

    gpu.init()
    x = resolved(x.contiguous())  # the kernel reads a raw pointer row-major
    out = _out(x, lead, shape, perm)
    _native.gpu_reorient(
        *frame, x.data_ptr(), out.data_ptr(), x.element_size(), prod(lead), shape, perm, flips,
    )  # fmt: skip
    return out


def noise_fit_numpy(
    k: np.ndarray, sup: np.ndarray, policy: str, max_condition: float, threads: Any, knobs: dict
) -> tuple[dict, np.ndarray]:
    if k.dtype not in (np.complex64, np.complex128):
        raise TypeError(f"kspace must be complex64 or complex128, got {k.dtype}")
    k = np.ascontiguousarray(k)
    out = np.empty((k.shape[1], k.shape[1]), dtype=k.dtype)
    info = _native.noise_fit_cpu(
        k, sup, out, policy, max_condition=max_condition, threads=threads, **knobs
    )
    return info, out


def noise_fit_cpu(
    k: Any, *, sup: Any, policy: str, max_condition: float, threads: Any, **knobs: Any
) -> tuple[dict, Any]:
    import torch

    info, out = noise_fit_numpy(resolved(k).numpy(), sup, policy, max_condition, threads, knobs)
    return info, torch.from_numpy(out)


def noise_fit_cuda(
    k: Any, *, sup: Any, policy: str, max_condition: float, threads: Any, frame: tuple[int, int],
    **knobs: Any,
) -> tuple[dict, Any]:  # fmt: skip
    import torch

    from spectramr_io import gpu

    if k.dtype != torch.complex64:
        raise NotImplementedError(
            f"the CUDA noise fit takes complex64 k-space (cuFFT here is C2C), got {k.dtype}; "
            "it does not copy to the host or narrow the dtype behind the caller's back"
        )
    gpu.init()
    k = resolved(k.contiguous())
    shape = tuple(k.shape)
    need = _native.gpu_noise_fit_workspace(shape, *frame, knobs["acs_size"], knobs["kernel_size"])
    work = torch.empty(need + 256, dtype=torch.uint8, device=k.device)
    off = -work.data_ptr() % 256
    out = torch.empty((shape[1], shape[1]), dtype=torch.complex64, device=k.device)
    info = _native.gpu_noise_fit(
        *frame, k, out, shape, sup.tolist(), work[off : off + need], policy, max_condition=max_condition, threads=threads, **knobs,
    )  # fmt: skip
    return info, out


def nex_numpy(reps: list[np.ndarray], registration: str, threads: Any, **knobs: Any) -> dict:
    return _native.nex_average_cpu(
        [np.ascontiguousarray(r) for r in reps], registration, threads=threads, **knobs
    )


def nex_cpu(*reps: Any, registration: str, threads: Any = None, **knobs: Any) -> tuple[dict, Any]:
    import torch

    info = nex_numpy([resolved(r).numpy() for r in reps], registration, threads, **knobs)
    return info, torch.from_numpy(info.pop("kspace"))


def nex_cuda(
    *reps: Any, registration: str, frame: tuple[int, int], threads: Any = None, **knobs: Any
) -> tuple[dict, Any]:  # threads is a host knob; the device stage has no thread pool
    import torch

    from spectramr_io import gpu

    if any(r.dtype != torch.complex64 for r in reps):
        raise NotImplementedError(
            "the CUDA NEX average takes complex64 k-space (cuFFT here is C2C); "
            "it does not copy to the host or narrow the dtype behind the caller's back"
        )
    gpu.init()
    shape = tuple(reps[0].shape)
    need = _native.gpu_nex_workspace(len(reps), shape, *frame)
    work = torch.empty(need + 256, dtype=torch.uint8, device=reps[0].device)
    off = -work.data_ptr() % 256
    out = torch.empty(shape, dtype=torch.complex64, device=reps[0].device)
    info = _native.gpu_nex_average(
        *frame, [resolved(r.contiguous()) for r in reps], out, shape, work[off : off + need],
        registration, **knobs,
    )  # fmt: skip
    return info, out
