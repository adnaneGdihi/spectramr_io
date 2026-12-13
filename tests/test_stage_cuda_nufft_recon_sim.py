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
    per = options if isinstance(options, list) else [options] * kspace.shape[0]
    host = []
    for k in range(kspace.shape[0]):
        fields = {"kspace": T.ScalarImage(tensor=kspace[k].clone())}
        if traj is not None:
            fields["traj"] = traj[k].clone()
        subject = T.Subject(**fields, file_id=f"n{k}")  # a built row: options as overrides
        host.append(nat.plane_stage_apply(_shell(per[k]), subject, overrides=dict(per[k])))
    batch = {"kspace": {"data": kspace.cuda()},
             "file_id": [f"n{k}" for k in range(kspace.shape[0])]}  # fmt: skip
    if traj is not None:
        batch["traj"] = traj.cuda()
    dev = dict(gpu_stage.stage(NAME, batch, per).check())
    for k, h in enumerate(host):
        for key in ("input", "target"):
            want, got = h[key].data, dev[key]["data"][k].cpu()
            assert got.shape == want.shape and got.dtype == want.dtype == torch.complex64
            err = (got - want).abs().max() / want.abs().max().clamp_min(1e-30)
            assert err <= RTOL, f"{key} item {k}: {float(err):.3g}"
            eye = torch.eye(4, dtype=torch.float64)
            assert torch.equal(dev[key]["affine"][k].cpu().double(), eye)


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


def test_grid_past_one_million_cells():
    # 2 x 724 squared: 2.1M cells, past the one-level scan's 1024 x 1024.
    opts = _options("radial", 2, 4, trajectory="golden_angle", trajectory_scale=1.0)
    opts["im_size"] = [724, 724]
    k = torch.randn((1, 2, 8, 64, 1), generator=torch.Generator().manual_seed(1))
    _compare(opts, k)


def test_mixed_options_in_one_batch():
    golden = {"trajectory": "golden_angle", "trajectory_scale": 0.9}
    per = [_options("iterative", 2, 6, **golden), _options("none", 1, 3, **golden),
           _options("radial", 2, 4, **golden, kspace_layout="readout_major"),
           _options("iterative", 2, 6, **golden)]  # fmt: skip
    g = torch.Generator().manual_seed(5)
    _compare(per, torch.randn((4, 2 * C, A, A, 1), generator=g))


def test_mixed_sizes_raise_the_collate_refusal():
    golden = {"trajectory": "golden_angle", "trajectory_scale": 1.0}
    a, b = _options("none", 2, 6, **golden), _options("none", 2, 6, **golden)
    b["im_size"] = [H + 2, W]
    batch = {"kspace": {"data": _kspace().cuda()}, "file_id": ["a", "b"]}
    with pytest.raises(ValueError, match="one batch tensor cannot hold both"):
        gpu_stage.stage(NAME, batch, [a, b]).check()


def test_a_cached_plan_is_the_fresh_plan_and_the_capacity_is_stamped():
    # The second call of the same options hits the host plan cache; it must match the host again.
    opts = _options("iterative", 2, 6, trajectory="golden_angle", trajectory_scale=0.9)
    _compare(opts, _kspace())
    _compare(opts, _kspace())
    assert gpu.provenance()["host_plan_cache"] == "32 entries (default)"


@pytest.mark.parametrize("value", ["x", "-1", "4097"])
def test_an_invalid_cache_capacity_raises_naming_the_env(value):
    import os
    import subprocess
    import sys

    code = "from spectramr_io import gpu; gpu.provenance()"
    env = {**os.environ, "SPECTRAMR_IO_HOST_PLAN_CACHE": value}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "SPECTRAMR_IO_HOST_PLAN_CACHE" in r.stderr, r.stderr[-400:]
