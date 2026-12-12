"""Shared helpers of the ``.pt`` dict reader and writer tests: bitwise comparison of a read payload
with the payload ``torch.load(weights_only=True)`` returns, and the payloads both suites use."""

import struct

import numpy as np
import torch

DTYPES = [
    torch.float32,
    torch.float64,
    torch.float16,
    torch.bfloat16,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
    torch.complex64,
    torch.complex128,
    torch.uint16,
    torch.uint32,
    torch.uint64,
]

META = {
    "format_version": 1,
    "acs_size": 24,
    "eigen_threshold": 0.95,
    "shape": [18, 4, 256, 256],
    "file_id": "2022061001_T1",
    "source_files": ["a_T101.h5", "a_T102.h5"],
    "device": "cpu",
}


def base(dtype, shape=(3, 4, 5), seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype.is_complex:
        return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype) * (1 + 1j)
    if dtype == torch.bool:
        return torch.rand(shape, generator=g) > 0.5
    if dtype.is_floating_point:
        return (torch.randn(shape, generator=g) * 100).to(dtype)
    return torch.randint(0, 100, shape, generator=g).to(dtype)


def bits(t: torch.Tensor) -> np.ndarray:
    """The tensor's elements as numpy, half floats as their 16-bit words (the reader's form)."""
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.contiguous().view(torch.int16).numpy().view(np.uint16)
    return t.contiguous().numpy()


def same_array(got: np.ndarray, want: np.ndarray) -> None:
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert got.tobytes() == np.ascontiguousarray(want).tobytes()


def same(got, want, path="") -> None:
    """``got`` (read by the native reader) equals ``want`` (``torch.load``), bitwise and by type."""
    if isinstance(want, torch.Tensor):
        assert isinstance(got, np.ndarray), path
        same_array(got, bits(want))
    elif isinstance(want, dict):
        assert type(got) is dict and list(got) == list(want), path
        for k in want:
            same(got[k], want[k], f"{path}/{k}")
    elif isinstance(want, (list, tuple)):
        assert type(got) is type(want) and len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            same(g, w, f"{path}/{i}")
    elif isinstance(want, float):
        assert type(got) is float and struct.pack("<d", got) == struct.pack("<d", want), path
    else:
        assert type(got) is type(want) and got == want, (path, got, want)


def coil_store(dtype=torch.complex64, shape=(3, 4, 16, 16)):
    return {"maps": base(dtype, shape), "meta": dict(META), "extra": base(torch.float32, (5,))}
