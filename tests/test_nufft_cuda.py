"""The CUDA NUFFT bindings (`--features cuda` wheel): library loading, refusals, GPU parity.

The loading and refusal tests need no GPU, only torch's `nvidia` wheels; the parity, determinism,
sync and single-cuFFT tests run on a GPU node (V100, P100) and skip elsewhere.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

nat = pytest.importorskip("spectramr_io")
if not hasattr(nat, "nufft2d_cuda_init"):
    pytest.skip("the extension was built without --features cuda", allow_module_level=True)

H, W, M = 64, 48, 3000
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _torch_lib(package: str, stem: str) -> Path:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip(f"{package} (torch's CUDA wheel) is not installed")
    hits = sorted(Path(next(iter(spec.submodule_search_locations)), "lib").glob(f"{stem}.so.*"))
    if not hits:
        pytest.skip(f"no {stem}.so.* in {package}")
    return hits[0]


def torch_libs() -> tuple[Path, Path]:
    return _torch_lib("nvidia.cufft", "libcufft"), _torch_lib("nvidia.cuda_nvrtc", "libnvrtc")


def _fresh(code: str) -> subprocess.CompletedProcess:
    """`code` in a new interpreter, since the opened libraries are process-wide."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=300,
    )


def test_relative_path_is_refused() -> None:
    with pytest.raises(RuntimeError, match="must be absolute"):
        nat.nufft2d_cuda_init("libcufft.so", "libnvrtc.so")


def test_missing_file_is_refused() -> None:
    with pytest.raises(RuntimeError, match="cannot open cuFFT"):
        nat.nufft2d_cuda_init("/nonexistent/libcufft.so.11", "/nonexistent/libnvrtc.so.12")


def test_a_call_before_init_raises() -> None:
    r = _fresh(
        "import spectramr_io as n\n"
        "try:\n    n.nufft2d_cuda_contexts(0)\nexcept RuntimeError as e:\n    print('RAISED', e)\n"
    )
    assert r.returncode == 0, r.stderr
    # Without a driver the libcuda check fires first; with one, the missing init is named.
    assert "RAISED" in r.stdout
    assert "nufft2d_cuda_init" in r.stdout or "libcuda" in r.stdout


def test_init_reports_the_files_it_opened() -> None:
    cufft, nvrtc = torch_libs()
    r = _fresh(
        "import spectramr_io as n\n"
        "print(n.nufft2d_cuda_libraries())\n"
        f"n.nufft2d_cuda_init({str(cufft)!r}, {str(nvrtc)!r})\n"
        f"n.nufft2d_cuda_init({str(cufft)!r}, {str(nvrtc)!r})\n"
        "print(n.nufft2d_cuda_libraries())\n"
    )
    assert r.returncode == 0, r.stderr
    before, after = r.stdout.strip().splitlines()
    assert before == "None"
    assert str(cufft) in after and str(nvrtc) in after


def test_a_second_init_with_other_files_is_refused(tmp_path: Path) -> None:
    cufft, nvrtc = torch_libs()
    other = tmp_path / cufft.name
    other.symlink_to(cufft)
    r = _fresh(
        "import spectramr_io as n\n"
        f"n.nufft2d_cuda_init({str(cufft)!r}, {str(nvrtc)!r})\n"
        "try:\n"
        f"    n.nufft2d_cuda_init({str(other)!r}, {str(nvrtc)!r})\n"
        "except RuntimeError as e:\n    print('RAISED', e)\n"
    )
    assert r.returncode == 0, r.stderr
    assert "RAISED" in r.stdout and "already initialised" in r.stdout


# --- GPU -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dev() -> torch.device:
    cufft, nvrtc = torch_libs()
    nat.nufft2d_cuda_init(str(cufft), str(nvrtc))
    return torch.device("cuda", torch.cuda.current_device())


def _stream(dev: torch.device) -> int:
    return torch.cuda.current_stream(dev).cuda_stream


def _radial(spokes: int, n: int) -> np.ndarray:
    ang = np.arange(spokes) * math.pi * (3 - math.sqrt(5))
    r = (np.arange(n) - n / 2) / (n / 2) * math.pi
    k = np.stack([np.outer(np.cos(ang), r).ravel(), np.outer(np.sin(ang), r).ravel()])
    return np.ascontiguousarray(k[:, :M].astype(np.float32))


def _plan(dev: torch.device, traj: torch.Tensor) -> torch.Tensor:
    lay = nat.nufft2d_cuda_plan_layout(M, H, W)
    buf = torch.empty(lay["bytes"], dtype=torch.uint8, device=dev)
    nat.nufft2d_cuda_plan(dev.index, _stream(dev), traj.data_ptr(), M, H, W, buf.data_ptr())
    return buf


def _apply(dev, adjoint, buf, src, items, weights=None, sorted_=True) -> torch.Tensor:
    shape = (items, H, W) if adjoint else (items, M)
    out = torch.empty(shape, dtype=torch.complex64, device=dev)
    grid = torch.empty(items, 2 * H, 2 * W, dtype=torch.complex64, device=dev)
    wp = 0 if weights is None else weights.data_ptr()
    nb = nat.nufft2d_cuda_work_bytes(dev.index, H, W, items)
    work = torch.empty(max(nb, 1), dtype=torch.uint8, device=dev)
    nat.nufft2d_cuda_apply(
        adjoint, dev.index, _stream(dev), buf.data_ptr(), M, H, W,
        src.data_ptr(), out.data_ptr(), grid.data_ptr(), items, weights=wp, sorted=sorted_,
        work=work.data_ptr(), work_bytes=nb,
    )  # fmt: skip
    return out


def _rel(a: torch.Tensor, b: np.ndarray) -> float:
    a64 = a.cpu().numpy().astype(np.complex128)
    return float(np.abs(a64 - b).max() / np.abs(b).max())


@pytest.fixture(scope="module")
def case(dev):
    rng = np.random.default_rng(0)
    k = _radial(64, 64)
    x = (rng.standard_normal((3, H, W)) + 1j * rng.standard_normal((3, H, W))).astype(np.complex64)
    y = (rng.standard_normal((3, M)) + 1j * rng.standard_normal((3, M))).astype(np.complex64)
    wt = rng.uniform(0.1, 1.0, M).astype(np.float32)
    t = {n: torch.from_numpy(v).to(dev) for n, v in (("k", k), ("x", x), ("y", y), ("w", wt))}
    return k, x, y, wt, t, _plan(dev, t["k"])


@GPU
def test_forward_matches_the_cpu_kernel(dev, case) -> None:
    k, x, _, _, t, buf = case
    ref = np.empty((3, M), np.complex64)
    nat.nufft2d_forward_into(k, x, ref)
    assert _rel(_apply(dev, False, buf, t["x"], 3), ref) < 1e-5


@GPU
@pytest.mark.parametrize("weighted", [False, True])
def test_adjoint_matches_the_cpu_kernel(dev, case, weighted) -> None:
    k, _, y, wt, t, buf = case
    ref = np.empty((3, H, W), np.complex64)
    nat.nufft2d_adjoint_into(k, y, ref, weights=wt if weighted else None)
    got = _apply(dev, True, buf, t["y"], 3, weights=t["w"] if weighted else None)
    assert _rel(got, ref) < 1e-5


@GPU
def test_sorted_adjoint_is_bitwise_deterministic(dev, case) -> None:
    *_, t, buf = case
    a = _apply(dev, True, buf, t["y"], 3)
    b = _apply(dev, True, buf, t["y"], 3)
    assert torch.equal(a, b)


@GPU
def test_apply_never_syncs_the_host(dev, case) -> None:
    *_, t, buf = case
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _apply(dev, False, buf, t["x"], 3)
        _apply(dev, True, buf, t["y"], 3)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _mapped(stem: str) -> set[str]:
    with open("/proc/self/maps") as fh:
        return {os.path.realpath(ln.split()[-1]) for ln in fh if f"/{stem}.so" in ln}


@GPU
def test_the_process_maps_one_cufft(dev, case) -> None:
    *_, t, buf = case
    _apply(dev, False, buf, t["x"], 3)
    # A real 1-D transform makes torch map its own cuFFT; it is not k-space (the rule-2 exemption).
    torch.fft.rfft(torch.ones(64, device=dev))
    torch.cuda.synchronize()
    cufft, nvrtc = torch_libs()
    assert _mapped("libcufft") == {os.path.realpath(cufft)}
    assert os.path.realpath(nvrtc) in _mapped("libnvrtc")


@GPU
@pytest.mark.parametrize("adjoint", [False, True])
def test_a_call_without_work_allocates_through_torch_and_matches(dev, case, adjoint) -> None:
    """No ``work=``: the work area is a torch tensor (device usage moves only by what torch
    reserves) and the output is bitwise the ``work=`` call's."""
    *_, t, buf = case
    items = 2  # a batch no other test plans, so the held work area is made here
    src = (t["y"] if adjoint else t["x"])[:items].contiguous()
    ref = _apply(dev, adjoint, buf, src, items)  # plans cuFFT for this batch, with work=
    shape = (items, H, W) if adjoint else (items, M)
    out = torch.empty(shape, dtype=torch.complex64, device=dev)
    grid = torch.empty(items, 2 * H, 2 * W, dtype=torch.complex64, device=dev)
    torch.cuda.synchronize()
    free0, reserved0 = torch.cuda.mem_get_info(dev)[0], torch.cuda.memory_reserved(dev)
    nat.nufft2d_cuda_apply(
        adjoint, dev.index, _stream(dev), buf.data_ptr(), M, H, W,
        src.data_ptr(), out.data_ptr(), grid.data_ptr(), items,
    )  # fmt: skip
    torch.cuda.synchronize()
    free1, reserved1 = torch.cuda.mem_get_info(dev)[0], torch.cuda.memory_reserved(dev)
    assert free0 - free1 == reserved1 - reserved0
    assert torch.equal(out, ref)
