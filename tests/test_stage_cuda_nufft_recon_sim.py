"""NufftAdjointRecon on CUDA (lane L9g) against the host head stage, item by item.

The device adjoint sums the spread in another order than the host's serial loop and runs its
grid FFT on cuFFT, so the images agree to 1e-4 of each item's peak (REPIN.md); golden-angle DCF
weights are the host's own, and Pipe-Menon on a trajectory tensor runs on the device.
"""

from __future__ import annotations

import math

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

NAME = "NufftAdjointRecon"
RTOL = 1e-4
B, C, A, S, H, W = 2, 3, 12, 16, 10, 8


def _shell(options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = NAME

        def _plane_options(self):
            return dict(options)

    return Shell()


def _options(dcf, gf, width, **extra):
    return {"kspace_key": "kspace", "keys": ["input", "target"], "density_compensation": dcf,
            "dcf_iterations": 3, "grid_factor": gf, "kernel_width": width, "kbwidth": 2.34,
            "precision_mode": "single", "im_size": [H, W], **extra}  # fmt: skip


def _kspace(readout=False):
    g = torch.Generator().manual_seed(9)
    k = torch.randn((B, 2 * C, A, S, 1), generator=g)
    return k.transpose(2, 3).contiguous() if readout else k


def _trajectory():
    g = torch.Generator().manual_seed(3)
    return (torch.rand((B, A * S, 3), generator=g) - 0.5) * (2 * math.pi * 0.9)


def _compare(options, kspace, traj=None):
    stage = _shell(options)
    host = []
    for k in range(B):
        fields = {"kspace": T.ScalarImage(tensor=kspace[k].clone())}
        if traj is not None:
            fields["traj"] = traj[k].clone()
        host.append(stage(T.Subject(**fields, file_id=f"n{k}")))
    batch = {"kspace": {"data": kspace.cuda()}, "file_id": [f"n{k}" for k in range(B)]}
    if traj is not None:
        batch["traj"] = traj.cuda()
    dev = dict(gpu_stage.stage(NAME, batch, options).check())
    for k, h in enumerate(host):
        for key in ("input", "target"):
            want, got = h[key].data, dev[key]["data"][k].cpu()
            assert got.shape == want.shape and got.dtype == want.dtype == torch.complex64
            err = (got - want).abs().max() / want.abs().max().clamp_min(1e-30)
            assert err <= RTOL, f"{key} item {k}: {float(err):.3g}"
            assert torch.equal(dev[key]["affine"][k].cpu().double(), torch.eye(4, dtype=torch.float64))


@pytest.mark.parametrize("dcf", ["none", "radial", "iterative"])
@pytest.mark.parametrize("gf, width", [(2, 6), (1, 4), (2, 3)])
@pytest.mark.parametrize("readout", [False, True])
def test_golden_angle_matches_host(dcf, gf, width, readout):
    layout = "readout_major" if readout else "acquisition_major"
    opts = _options(dcf, gf, width, trajectory="golden_angle", trajectory_scale=0.9,
                    kspace_layout=layout)  # fmt: skip
    _compare(opts, _kspace(readout))


@pytest.mark.parametrize("dcf", ["none", "radial", "iterative"])
@pytest.mark.parametrize("gf, width", [(2, 6), (2, 3)])
def test_trajectory_tensor_matches_host(dcf, gf, width):
    opts = _options(dcf, gf, width, trajectory_key="traj", trajectory_scale=1.0)
    _compare(opts, _kspace(), _trajectory())


def test_double_kspace_raises_like_the_host():
    opts = _options("none", 2, 6, trajectory="golden_angle", trajectory_scale=1.0)
    batch = {"kspace": {"data": _kspace().double().cuda()}, "file_id": ["a", "b"]}
    with pytest.raises(ValueError, match="precision 'double'"):
        gpu_stage.stage(NAME, batch, opts).check()
