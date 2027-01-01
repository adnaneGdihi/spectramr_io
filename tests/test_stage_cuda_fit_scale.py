"""The CUDA `CentredFit` and `FixedScale` stages: bitwise the host stage run on each item.

`CentredFit` crops or zero-pads an array field about its centre (the leading axis included);
`FixedScale` turns uint8 images into the precision plan's float dtype.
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


def _host(name, subject, options):
    """These are dataset-level stages: the plane builds them from the options it is handed."""
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

    return nat.plane_stage_apply(Shell(), subject, overrides=dict(options))


def _bits(t):
    t = t.contiguous()
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


FITS = [
    ((4, 9, 7), (4, 6, 10), torch.complex64),
    ((5, 8), (3, 11), torch.float32),
    ((3, 6, 5, 4), (5, 4, 5, 6), torch.complex128),
    ((7, 6, 5), (7, 6, 5), torch.float64),
    ((6, 6), None, torch.float32),
]


@GPU
@pytest.mark.parametrize("src,dst,dtype", FITS)
def test_centred_fit_is_bitwise_the_host(src, dst, dtype) -> None:
    b = 3
    g = torch.Generator().manual_seed(len(src))
    x = torch.randn((b, *src), generator=g, dtype=torch.float64).to(dtype)
    if dtype.is_complex:
        x = x + 1j * torch.randn((b, *src), generator=g, dtype=torch.float64).to(dtype)
    seed_specials(x)
    x.view(-1)[2] = float("nan")
    order = list(range(len(src)))
    opts = {"key": "kspace", "order": order} | ({} if dst is None else {"shape": list(dst)})
    pad = T.ScalarImage(tensor=torch.zeros(1, 2, 2, 2))  # a Subject needs one image
    host = torch.stack([_host("CentredFit", T.Subject(kspace=x[k].clone(), input=pad), opts)
                        ["kspace"] for k in range(b)])  # fmt: skip
    r = gpu_stage.stage("CentredFit", {"kspace": x.cuda()}, opts, image="kspace")
    got = r["kspace"].cpu()
    assert (got.shape, got.dtype) == (host.shape, host.dtype)
    assert torch.equal(_bits(got), _bits(host))


SCALES = [("single", None, torch.float32), ("double", None, torch.float64),
          ("half", None, torch.float16), ("header", None, torch.float32),
          ("single", "torch.float64", torch.float32)]  # fmt: skip


@GPU
@pytest.mark.parametrize("precision,compute,want", SCALES)
def test_fixed_scale_is_bitwise_the_host(precision, compute, want) -> None:
    g = torch.Generator().manual_seed(3)
    x = torch.randint(0, 256, (2, 1, 9, 8, 5), generator=g, dtype=torch.uint8)
    opts = {"keys": ["input", "absent"], "divisor": 7.3, "precision": precision,
            "compute": compute}  # fmt: skip
    host = torch.stack([
        _host("FixedScale", T.Subject(input=T.ScalarImage(tensor=x[k].clone())), opts)["input"].data
        for k in range(2)
    ])  # fmt: skip
    r = gpu_stage.stage("FixedScale", {"input": x.cuda()}, opts, image="input")
    got = r["input"].cpu()
    assert got.dtype == host.dtype == want
    assert torch.equal(_bits(got), _bits(host))


@GPU
def test_fixed_scale_of_a_float_image_raises_the_hosts_error() -> None:
    x = torch.rand((2, 1, 4, 4, 4), device="cuda")
    opts = {"keys": ["input"], "divisor": 255.0, "precision": "single", "compute": None}
    with pytest.raises(Exception, match="FixedScale scales uint8 images"):
        gpu_stage.stage("FixedScale", {"input": x}, opts, image="input")
