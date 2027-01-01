"""The CUDA layout stages (`SelectMiddleSlice`, `_EnsureMinimumSpatialSize`, `SlabToChannel`,
`ComplexToRealTransform`, `CoordinateGridTransform`): bitwise the host stage on each item.

They move bytes, so every key, shape, dtype and bit (NaN payloads included) must match.
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import (  # noqa: F401
    assert_bitwise,
    assert_close,
    assert_nan_bytes,
    seed_specials,
)

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3


def _shell(name, options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _bits(t):
    t = t.contiguous()
    if t.is_complex():
        t = torch.view_as_real(t).contiguous()
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _vol(shape, dtype=torch.float32, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = x + 1j * torch.randn((B, *shape), generator=g, dtype=torch.float64)
    x = seed_specials(x.to(dtype))
    x.view(-1)[1] = float("nan")
    return x


def _run(name, opts, entries, arrays=()):
    """Host per item vs device; `entries` maps a key to a batch tensor (images), `arrays` lists
    keys that are plain array fields on the host."""
    stage = _shell(name, opts)
    host = []
    for k in range(B):
        fields = {
            key: (v[k].clone() if key in arrays else T.ScalarImage(tensor=v[k].clone()))
            for key, v in entries.items()
        }
        host.append(stage(T.Subject(**fields)))
    dev = gpu_stage.stage(name, {k: v.cuda() for k, v in entries.items()}, opts, image="input")
    return host, dev


def _same(host, dev, keys):
    for key in keys:
        if not torch.is_tensor(dev[key]):  # host meta (coord_resolution): the collated list
            assert dev[key] == [h[key] for h in host], key
            continue
        want = torch.stack([
            h[key].data if hasattr(h[key], "data") else torch.as_tensor(h[key]) for h in host
        ])  # fmt: skip
        got = dev[key].cpu()
        assert (got.shape, got.dtype) == (want.shape, want.dtype), (key, got.shape, want.shape)
        assert torch.equal(_bits(got), _bits(want)), key


@GPU
@pytest.mark.parametrize("shape", [(2, 9, 8, 7), (1, 6, 5, 1)])
def test_select_middle_slice(shape) -> None:
    e = {"input": _vol(shape), "target": _vol(shape, seed=2)}
    host, dev = _run("SelectMiddleSlice", {"include": ["input"]}, e)
    _same(host, dev, ["input", "target"])


@GPU
@pytest.mark.parametrize("min_size", [(12, 5, 9), (1, 1, 1), (9, 9, 2)])
def test_ensure_minimum_spatial_size(min_size) -> None:
    e = {"input": _vol((2, 9, 4, 7)), "acquired_extent": torch.tensor([[9, 4, 7]] * B)}
    host, dev = _run("_EnsureMinimumSpatialSize", {"min_size": list(min_size)}, e,
                     arrays=("acquired_extent",))  # fmt: skip
    _same(host, dev, ["input", "acquired_extent"])


@GPU
@pytest.mark.parametrize("when", ["width_above_one", "depth_above_one"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.uint8])
def test_slab_to_channel(when, dtype) -> None:
    x = _vol((2, 5, 4, 3), dtype) if dtype != torch.uint8 else torch.randint(0, 9, (B, 2, 5, 4, 3),
                                                                            dtype=dtype)
    host, dev = _run("SlabToChannel", {"include": ["input"], "flatten_when": when}, {"input": x})
    _same(host, dev, ["input"])


@GPU
@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("dtype,narrow", [(torch.complex64, "float32"),
                                          (torch.complex128, "float32"),
                                          (torch.complex128, "source")])  # fmt: skip
def test_complex_to_real(interleave, dtype, narrow) -> None:
    e = {"input": _vol((3, 6, 5, 2), dtype), "target": _vol((3, 6, 5, 2), dtype, seed=4)}
    opts = {"keys": ["input"], "interleave": interleave, "interleaved_dtype": narrow}
    host, dev = _run("ComplexToRealTransform", opts, e)
    _same(host, dev, ["input", "target"])


@GPU
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("batch", [True, False])
def test_coordinate_grid(normalize, batch) -> None:
    opts = {"enabled": True, "normalize": normalize, "include_batch_dim": batch}
    host, dev = _run("CoordinateGridTransform", opts, {"input": _vol((1, 7, 1, 5))})
    _same(host, dev, ["coords", "coord_resolution"])
