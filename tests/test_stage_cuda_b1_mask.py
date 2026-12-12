"""The CUDA `DoubleAngleB1`: bitwise the host stage on each item."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_bitwise, seed_specials  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
LAYOUT = "bart_flip_layout"


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _recon(dtype, chans, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, chans, 7, 6, 3), generator=g, dtype=torch.float64).to(dtype)
    x[:, 0].view(-1)[:9] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0,
                                         1e-45, -1e-40, 2.0, -5e-9], dtype=dtype)  # fmt: skip
    seed_specials(x)
    return x


def _b1_opts(flip):
    return {"key": "input", "output": "b1_map", "layout": LAYOUT, "flip_deg": flip}


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("flip", [60.0, 7.5])
def test_double_angle_b1_is_bitwise_the_host(dtype, stride, flip) -> None:
    opts, x = _b1_opts(flip), _recon(dtype, 2 * stride + 1)
    stage = _shell("DoubleAngleB1", opts)
    host = []
    for k in range(B):
        s = T.Subject(input=T.ScalarImage(tensor=x[k].clone()), **{LAYOUT: [2, stride]})
        out = stage(s)
        assert LAYOUT not in out
        host.append(out["b1_map"].data)
    host = torch.stack(host)
    meta = [{LAYOUT: [2, stride]} for _ in range(B)]
    dev = gpu_stage.stage("DoubleAngleB1", {"input": x.cuda()}, opts, image="input", meta=meta)
    got = dev["b1_map"].cpu()
    assert (got.shape, got.dtype) == (host.shape, host.dtype) and LAYOUT not in dev
    assert_bitwise(got, host, "b1_map")


@GPU
def test_double_angle_b1_raises_the_hosts_errors() -> None:
    x = torch.rand((B, 4, 4, 4, 2), device="cuda")
    with pytest.raises(ValueError, match="requires >= 2 flip measurements; got 1"):
        gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(60.0), meta=[{LAYOUT: [1, 1]}] * B)
    with pytest.raises(ValueError, match="holds no 2 flip channels at stride 3"):
        gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(60.0), meta=[{LAYOUT: [2, 3]}] * B)
    with pytest.raises(ValueError, match="stamps 'bart_flip_layout' but no flip_deg"):
        gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(None), meta=[{LAYOUT: [2, 1]}] * B)
    none = gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(None), meta=[{}] * B)
    assert "b1_map" not in none
