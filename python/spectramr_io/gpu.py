"""The batch-level CUDA degrade stage: degradations on whole batches already on the device.

Opt-in. Build the extension with ``--features cuda``; the default wheel has no device stage and
every call here raises. torch owns every buffer and the stream: the stage reads ``data_ptr()``,
enqueues NVRTC kernels and cuFFT transforms on ``torch.cuda.current_stream()`` and never
synchronises the host, allocates device memory outside torch or copies to the host. cuFFT and
NVRTC (and cuBLAS) are opened from the files torch itself uses, so the process holds one of each.

A call takes the options, seed and ``theta`` that ``degrade_into`` takes and runs the same checks;
draws come from the same stream at the same counters, so a device batch matches the host batch to
the FFT's rounding. Nothing falls back to the host: no CUDA device, a CPU tensor or an op without
a device stage raises.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from spectramr_io import _native, dispatch, gpu_status
from spectramr_io.gpu_status import check, take  # noqa: F401  (the device status checks)

_LIBS = (("nvidia.cufft", "libcufft"), ("nvidia.cuda_nvrtc", "libnvrtc"))


def available() -> bool:
    """Whether this extension was built with the device stage (not whether a GPU is present)."""
    return hasattr(_native, "gpu_degrade")


def _require_build() -> None:
    if not available():
        raise RuntimeError(
            "spectramr_io was built without the CUDA device stage; rebuild with "
            "`maturin build --features cuda` (degrade_into runs every op on the host)"
        )


def _mapped(stem: str) -> set[str]:
    try:
        with open("/proc/self/maps") as fh:
            return {ln.split()[-1] for ln in fh if f"/{stem}.so." in ln}
    except OSError:
        return set()


def _torch_library(package: str, stem: str) -> str:
    """The copy torch has mapped, else the one its ``nvidia`` wheel ships; never a system copy."""
    mapped = _mapped(stem)
    if len(mapped) > 1:
        raise RuntimeError(f"the CUDA stage found {len(mapped)} {stem} copies: {sorted(mapped)}")
    if mapped:
        return mapped.pop()
    spec = importlib.util.find_spec(package)
    hits: list[Path] = []
    if spec is not None and spec.submodule_search_locations:
        hits = sorted(Path(next(iter(spec.submodule_search_locations)), "lib").glob(f"{stem}.so.*"))
    if not hits:
        raise RuntimeError(f"the CUDA stage needs torch's {stem} ({package}), not installed")
    return str(hits[0])


@cache  # a failure raises and is not cached
def init() -> None:
    """Open torch's cuFFT and NVRTC once; raises without the build feature or a CUDA device."""
    _require_build()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the CUDA degrade stage needs a CUDA device and torch sees none")
    # A ROCm torch answers to the name "cuda" too.
    if getattr(torch.version, "hip", None):
        raise NotImplementedError(
            "spectramr_io's device stage runs on NVIDIA GPUs only; this torch is built for AMD "
            f"(ROCm {torch.version.hip}). Use the host entries or a CUDA torch"
        )
    torch.cuda.init()
    _native.gpu_init(*(_torch_library(p, s) for p, s in _LIBS))
    _native.gpu_init_cublas(_torch_library("nvidia.cublas", "libcublas"))
    _native.gpu_set_pinned_allocator(_pinned)
    # Setting is idempotent for one torch, so it is not read back.
    _native.set_quantile_rank_rule(_torch_ranks_in_input_dtype())


def set_kernel_cache(directory: str | Path | None) -> None:
    """Keep the compiled kernel modules in ``directory`` (absolute, created if missing), so a later
    process reads them instead of compiling; ``None``, the default, compiles in every process.

    Call it before the first device call: a module already loaded is not written. The files are
    code the GPU runs, so the directory must be writable only by accounts you trust. An edited
    kernel, another NVRTC or another GPU architecture gets its own file; deleting any is safe.
    ``provenance()["kernel_cache"]`` says how many modules were read and compiled.
    """
    _require_build()
    _native.gpu_set_kernel_cache(None if directory is None else Path(directory))


def _pinned(nbytes: int) -> Any:
    """Staging memory for the device calls' host tables, from torch's caching host allocator."""
    import torch

    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def _torch_ranks_in_input_dtype() -> bool:
    """Whether this torch ranks a quantile in the input dtype (<= 2.13) or float64 (2.14): the
    probe of ``spectramr.core.quantile``, so the device quantile needs no import order."""
    import torch

    x = (torch.arange(10_000) >= 9_900).to(torch.float32)
    pos = torch.tensor(0.99, dtype=torch.float32) * (x.numel() - 1)
    return bool(torch.quantile(x, 0.99) == pos - pos.floor())


def provenance(shape: tuple[int, int, int, int] | None = None) -> dict[str, str]:
    """Libraries the stage opened, the cuBLAS pins, the host and cuFFT plan caches' capacities
    and, for ``shape``, the rigid_motion route."""
    _require_build()
    return dict(_native.gpu_provenance(shape))


def ops() -> list[tuple[str, str]]:
    """The ``(source, axis)`` pairs the device stage runs."""
    _require_build()
    return list(_native.gpu_degrade_ops())


def _as_batch(t: Any, name: str) -> Any:
    import torch

    if not isinstance(t, torch.Tensor) or t.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor; the device stage never runs on the host")
    if t.dtype not in (torch.complex64, torch.float32):
        raise TypeError(f"{name} must be complex64 or float32, got {t.dtype}")
    if t.dim() == 5 and t.shape[-1] == 1:
        t = t.squeeze(-1)
    if t.dim() != 4:
        raise ValueError(f"{name} must be (B, C, H, W) or (B, C, H, W, 1), got {tuple(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous (tensor.contiguous())")
    return t


def degrade(
    source: str,
    axis: str,
    x: Any,
    theta: float,
    master_seed: int | None,
    *,
    options: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    out: Any | None = None,
    pool: str | None = None,
    chain: Sequence[str] | None = None,
) -> Any:
    """``(source, axis)`` at ``theta`` on the device batch ``x``, as ``degrade_into`` on the host.

    ``pool`` (``"call"`` or ``"sample"``) is required by, and only read by, the core ops that pool
    a statistic, as ``degrade_into``'s; ``chain`` names further twin stages run with ``axis``
    (``twin_native`` only), as ``degrade_into``'s. Returns ``out`` (allocated like ``x`` when not given; it must not overlap ``x``). Enqueued on
    ``x``'s device's current stream; nothing waits for it.
    """
    import torch

    init()
    xb = _as_batch(x, "x")
    if out is None:
        out = torch.empty_like(x)
    ob = _as_batch(out, "out")
    if ob.shape != xb.shape or ob.dtype != xb.dtype or ob.device != xb.device:
        raise ValueError("out must have x's shape, dtype and device")
    dispatch.refuse_flagged(ob, "degrade")
    lo, hi = xb.data_ptr(), xb.data_ptr() + xb.numel() * xb.element_size()
    if ob.data_ptr() < hi and lo < ob.data_ptr() + ob.numel() * ob.element_size():
        raise ValueError("out overlaps x; the device stage writes out while it reads x")
    dev = xb.device.index
    dtype = str(xb.dtype).removeprefix("torch.")
    shape = list(xb.shape)
    opts = dict(options) if options else None
    chain = list(chain) if chain else None
    inp = dict(inputs) if inputs else None
    nbytes = _native.gpu_degrade_workspace(
        source,
        axis,
        shape,
        dtype,
        dev,
        float(theta),
        master_seed,
        options=opts,
        pool=pool,
        chain=chain,
        inputs=inp,
    )
    ws = torch.empty(nbytes, dtype=torch.uint8, device=xb.device)
    stream = dispatch.frame(xb.device)[1]
    status, rec = None, None
    if _native.gpu_degrade_reasons(source, axis):
        from spectramr_io import gpu_status

        status = torch.empty(shape[0], dtype=torch.int32, device=xb.device)
        rec = gpu_status.reserve(f"{source}/{axis}", (), xb.device)
    _native.gpu_degrade(
        source, axis, dev, stream, dispatch.resolved(xb), ob, shape, dtype, float(theta),
        master_seed, ws,
        options=opts, inputs=inp, pool=pool, chain=chain, status=status, record=rec,
    )  # fmt: skip
    if status is not None:
        gpu_status.landed(xb.device)
    return out


class DeviceStage:
    """A chain of degradations run on one key of a batch dict of CUDA tensors.

    ``steps`` are ``(source, axis, options)``; each step reads the previous step's output, two
    buffers ping-pong, and the batch's tensor is replaced by the result. ``theta`` and
    ``master_seed`` are per call, as ``degrade_into`` takes them.
    """

    def __init__(self, steps: Iterable[tuple[str, str, Mapping[str, Any] | None]]) -> None:
        self.steps = [(s, a, dict(o or {})) for s, a, o in steps]
        supported = set(ops())
        for s, a, _ in self.steps:
            if (s, a) not in supported:
                raise NotImplementedError(f"{s}/{a} has no CUDA stage; it runs {sorted(supported)}")

    def __call__(
        self, batch: dict[str, Any], theta: float, master_seed: int | None, key: str = "input"
    ) -> dict[str, Any]:
        import torch

        x = batch[key]
        bufs = [torch.empty_like(x), torch.empty_like(x)]
        for i, (s, a, o) in enumerate(self.steps):
            x = degrade(s, a, x, theta, master_seed, options=o, out=bufs[i % 2])
        batch[key] = x
        return batch


def transform_ops() -> list[str]:
    """The stage transforms the device runs (``transform``'s ``name``)."""
    _require_build()
    return list(_native.gpu_transform_ops())


def transform(
    name: str,
    x: Any,
    items: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    seeds: Iterable[int] | None = None,
    image: str = "input",
    out: Any | None = None,
) -> Any:
    """Stage ``name`` on the float32 device batch ``x`` ``(B, C, X, Y, Z)``, one item per image.

    ``items`` holds each item's options (one mapping for all, or ``B`` of them): the deterministic
    twin's, as a random stage records them (``Ghosting``'s ``num_ghosts``/``axis``/``intensity``/
    ``restore``, ``BiasField``'s ``coefficients``/``order``/``invert``, ``Spike``'s
    ``spikes_positions``/``intensity``/``invert``, ``RandomRicianNoise``'s ``noise_level``,
    ``RandomMotionBlur``'s ``motion_intensity``/``blur_kernel_size``/``instance_key``). A per-image
    option map is read at ``image``. ``seeds`` are the items' stream keys for a stage that draws:
    ``plane_draw_seed(root, pass, sample, op, k)`` for ``RandomRicianNoise``, the instance's
    ``derive_seed(root, "data_sample", ["plane|run|RandomMotionBlur|direction|<instance_key>"])``
    for ``RandomMotionBlur``. Returns
    ``out`` (allocated like ``x`` when not given; it must not overlap ``x``), enqueued on ``x``'s
    device's current stream; nothing waits for it. A stage that checks its data (one with status
    reasons, ``ZNormalization``) folds its per-item status into the device record, so
    :func:`check` raises the message ``gpu_stage.stage(...).check()`` raises, item ``k`` named
    ``item k``.
    """
    import torch

    init()
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError("x must be a CUDA tensor; the device stage never runs on the host")
    if x.dtype != torch.float32 or x.dim() != 5 or not x.is_contiguous():
        raise ValueError(
            f"x must be a contiguous float32 (B, C, X, Y, Z) tensor, got {x.dtype} {tuple(x.shape)}"
        )
    per = [dict(items)] * x.shape[0] if isinstance(items, Mapping) else [dict(i) for i in items]
    if out is None:
        out = torch.empty_like(x)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have x's shape, dtype and device")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    dispatch.refuse_flagged(out, name)
    lo, hi = x.data_ptr(), x.data_ptr() + x.numel() * 4
    if out.data_ptr() < hi and lo < out.data_ptr() + out.numel() * 4:
        raise ValueError("out overlaps x; the device stage writes out while it reads x")
    dev, shape = x.device.index, list(x.shape)
    keys = None if seeds is None else [int(s) for s in seeds]
    nbytes = _native.gpu_transform_workspace(name, shape, per, dev, image=image, seeds=keys)
    ws = torch.empty(max(nbytes, 1), dtype=torch.uint8, device=x.device)
    stream = dispatch.frame(x.device)[1]
    cells, record = None, None
    if _native.gpu_stage_reasons(name):  # int32 (B,) codes, then two float64 aux per item
        b = shape[0]
        cells = torch.empty(2 * ((b + 1) // 2) + 4 * b, dtype=torch.int32, device=x.device)
        ids = tuple(f"item {k}" for k in range(b))
        record = gpu_status.reserve(name, ids, x.device, tuple(per), image=image)
    _native.gpu_transform(
        name, dev, stream, dispatch.resolved(x), out, shape, per, ws, seeds=keys, image=image,
        status=cells, record=record,
    )  # fmt: skip
    if cells is not None:
        gpu_status.landed(x.device)
    return out
