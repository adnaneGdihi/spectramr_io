"""The CUDA Pipe-Menon prefix DCF and the device-written trajectories against the CPU kernels
(`--features cuda` wheel, a GPU node; V100 and P100). Skipped elsewhere."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

nat = pytest.importorskip("spectramr_io")
if not hasattr(nat, "nufft2d_cuda_prefix_dcf"):
    pytest.skip("the extension was built without --features cuda", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

H = W = 32
#: Float32 sums in another order (the CPU's scatter order, the taps rounded from float64):
#: a few ulp per cell over ~100 terms, and the fixed point contracts, so the error does not grow.
RTOL = 2e-5


def _lib(package: str, stem: str) -> Path:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip(f"{package} (torch's CUDA wheel) is not installed")
    return sorted(Path(next(iter(spec.submodule_search_locations)), "lib").glob(f"{stem}.so.*"))[0]


@pytest.fixture(scope="module")
def dev() -> torch.device:
    nat.nufft2d_cuda_init(
        str(_lib("nvidia.cufft", "libcufft")), str(_lib("nvidia.cuda_nvrtc", "libnvrtc"))
    )
    return torch.device("cuda", torch.cuda.current_device())


def _stream(dev) -> int:
    return torch.cuda.current_stream(dev).cuda_stream


def _traj() -> np.ndarray:
    k, _ = nat.nufft_trajectory(
        "spiral",
        H,
        W,
        {"num_arms": 6, "num_turns": 2.0, "samples_per_arm": 96, "golden_angle": True},
    )
    return np.ascontiguousarray(k)


def _run(dev, k, lens, iters=10, normalise=True, traj=None) -> torch.Tensor:
    m, t = k.shape[1], len(lens)
    tj = torch.from_numpy(k).to(dev) if traj is None else traj
    plan = torch.empty(
        nat.nufft2d_cuda_plan_layout(m, H, W)["bytes"], dtype=torch.uint8, device=dev
    )
    scratch = torch.empty(
        nat.nufft2d_cuda_dcf_scratch_bytes(H, W, m, t), dtype=torch.uint8, device=dev
    )
    out = torch.full((t, m), 7.0, device=dev)
    nat.nufft2d_cuda_prefix_dcf(
        dev.index, _stream(dev), tj.data_ptr(), m, H, W, lens, iters,
        plan.data_ptr(), scratch.data_ptr(), out.data_ptr(), normalise=normalise,
    )  # fmt: skip
    return out


@pytest.mark.parametrize("normalise", [True, False])
def test_prefix_dcf_matches_the_cpu_kernel(dev, normalise) -> None:
    k = _traj()
    lens = [k.shape[1], 400, 150]
    want = nat.nufft2d_prefix_dcf(k, lens, H, W, 10, normalise=normalise)
    got = _run(dev, k, lens, normalise=normalise).cpu().numpy()
    assert np.isfinite(got).all()
    assert not got[1, 400:].any() and not got[2, 150:].any()
    live = want != 0
    assert np.abs(got[live] / want[live] - 1).max() <= RTOL


def test_prefix_dcf_is_bitwise_reproducible(dev) -> None:
    k = _traj()
    lens = [k.shape[1], 400, 150]
    a, b = _run(dev, k, lens), _run(dev, k, lens)
    assert torch.equal(a, b)
    assert a.cpu().numpy().tobytes() == b.cpu().numpy().tobytes()


def test_prefix_dcf_rows_are_normalised(dev) -> None:
    k = _traj()
    got = _run(dev, k, [k.shape[1], 200]).cpu().numpy()
    assert abs(float(got[0].astype(np.float64).mean()) - 1.0) < 1e-4
    assert abs(float(got[1, :200].astype(np.float64).mean()) - 1.0) < 1e-4


def test_out_of_range_samples_are_refused(dev) -> None:
    k = _traj().copy()
    k[1, 5] = 5.0
    with pytest.raises(ValueError, match="outside"):
        _run(dev, k, [k.shape[1]])


@pytest.mark.parametrize("bad", [0, 10**6])
def test_bad_prefix_lengths_are_refused(dev, bad) -> None:
    with pytest.raises(ValueError, match="prefix length"):
        _run(dev, _traj(), [bad])


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("radial", {"num_spokes": 20}),
        ("golden_angle", None),
        ("spiral", {"num_arms": 5}),
        ("epi", {"acceleration": 2}),
    ],
)
def test_device_trajectory_is_the_cpu_trajectory_bitwise(dev, kind, params) -> None:
    k, d = nat.nufft_trajectory(kind, 40, 36, params)
    n = nat.nufft_trajectory_len(kind, 40, 36, params)
    assert n == k.shape[1]
    kt = torch.empty(2, n, device=dev)
    dt = torch.empty(n, device=dev)
    nat.nufft_cuda_trajectory(
        dev.index, _stream(dev), kind, 40, 36, kt.data_ptr(), dt.data_ptr(), params
    )
    assert kt.cpu().numpy().tobytes() == k.tobytes()
    assert dt.cpu().numpy().tobytes() == d.tobytes()


def test_device_trajectory_refuses_what_the_cpu_refuses(dev) -> None:
    kt = torch.empty(2, 4, device=dev)
    with pytest.raises(ValueError, match="Unknown trajectory type"):
        nat.nufft_cuda_trajectory(
            dev.index, _stream(dev), "cartesian", 8, 8, kt.data_ptr(), kt.data_ptr()
        )
