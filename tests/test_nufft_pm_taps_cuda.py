"""Pipe-Menon's tap phases on CUDA (`runtime/nufft_taps.cuh`): sincos gives the bits of cos and
sin, and both device paths repeat bit for bit. Each path's SHA-256 is printed (`pytest -s`, lines
`PMDIGEST ...`), so two wheels compare on one GPU by diffing their output. Skipped without CUDA.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import importlib.util
import math
from pathlib import Path

import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
if not hasattr(nat, "nufft2d_cuda_prefix_dcf"):
    pytest.skip("the extension was built without --features cuda", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

#: Both spellings of one tap over hashed phases in [-range, range], counting unequal bits.
KERNEL = b"""
extern "C" __global__ void differ(unsigned long long n, double range, unsigned long long* bad) {
    unsigned long long miss = 0;
    unsigned long long at = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    for (unsigned long long i = at; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long h = i * 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        h ^= h >> 31;
        double x = i == 0 ? 0.0 : i == 1 ? -0.0 : range * ((double)(long long)h * 0x1p-63);
        double sn, cs;
        sincos(x, &sn, &cs);
        miss += __double_as_longlong(cos(x)) != __double_as_longlong(cs);
        miss += __double_as_longlong(sin(x)) != __double_as_longlong(sn);
    }
    if (miss) atomicAdd(bad, miss);
}
"""
FLAGS = (b"-ftz=false", b"-prec-div=true", b"-prec-sqrt=true", b"-fmad=false")  # rt.rs FLAGS


def _lib(package: str, stem: str) -> str:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip(f"{package} (torch's CUDA wheel) is not installed")
    root = Path(next(iter(spec.submodule_search_locations)), "lib")
    return str(sorted(root.glob(f"{stem}.so.*"))[0])


def _cubin(source: bytes) -> bytes:
    rtc, prog, size = C.CDLL(_lib("nvidia.cuda_nvrtc", "libnvrtc")), C.c_void_p(), C.c_size_t()
    major, minor = torch.cuda.get_device_capability()
    opts = (f"--gpu-architecture=sm_{major}{minor}".encode(), *FLAGS)
    assert rtc.nvrtcCreateProgram(C.byref(prog), source, b"differ.cu", 0, None, None) == 0
    assert rtc.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*opts)) == 0
    assert rtc.nvrtcGetCUBINSize(prog, C.byref(size)) == 0
    out = C.create_string_buffer(size.value)
    assert rtc.nvrtcGetCUBIN(prog, out) == 0
    return out.raw


@pytest.mark.parametrize("reach", [0.25, math.pi, 1e4])
def test_sincos_has_the_bits_of_cos_and_sin(reach) -> None:
    n = 1 << 30
    bad = torch.zeros(1, dtype=torch.int64, device="cuda")  # makes torch's context current
    drv, mod, fn = C.CDLL("libcuda.so.1"), C.c_void_p(), C.c_void_p()
    assert drv.cuModuleLoadData(C.byref(mod), _cubin(KERNEL)) == 0
    try:
        assert drv.cuModuleGetFunction(C.byref(fn), mod, b"differ") == 0
        args = (C.c_uint64(n), C.c_double(reach), C.c_uint64(bad.data_ptr()))
        ptrs = (C.c_void_p * 3)(*(C.cast(C.byref(a), C.c_void_p) for a in args))
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert drv.cuLaunchKernel(fn, 4096, 1, 1, 256, 1, 1, 0, stream, ptrs, None) == 0
        assert int(bad) == 0
    finally:
        drv.cuModuleUnload(mod)


def _digest(name: str, *tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        assert bool(torch.isfinite(t).all())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    print(f"\nPMDIGEST {torch.cuda.get_device_name()} {name} {h.hexdigest()}")
    return h.hexdigest()


def _spiral(m: int, seed: int) -> torch.Tensor:
    """(2, M) float32 coordinates of a jittered spiral inside [-pi, pi]."""
    g = torch.Generator().manual_seed(seed)
    r = torch.linspace(0.0, 0.97 * math.pi, m, dtype=torch.float64)
    a = 41.0 * r + 0.01 * torch.rand(m, generator=g, dtype=torch.float64)
    return torch.stack((r * a.cos(), r * a.sin())).float().contiguous()


@pytest.mark.parametrize("size", [(32, 32), (33, 31), (96, 64)])
def test_prefix_dcf_repeats(size) -> None:
    h, w = size
    nat.nufft2d_cuda_init(
        _lib("nvidia.cufft", "libcufft"), _lib("nvidia.cuda_nvrtc", "libnvrtc")
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    m = 3 * h * w // 2
    lens = [m, m // 3]
    k = _spiral(m, 1).to(dev)

    def run() -> torch.Tensor:
        plan, scratch = (
            torch.empty(n, dtype=torch.uint8, device=dev)
            for n in (
                nat.nufft2d_cuda_plan_layout(m, h, w)["bytes"],
                nat.nufft2d_cuda_dcf_scratch_bytes(h, w, m, len(lens)),
            )
        )
        out = torch.full((len(lens), m), 7.0, device=dev)
        nat.nufft2d_cuda_prefix_dcf(
            dev.index, torch.cuda.current_stream(dev).cuda_stream, k.data_ptr(), m, h, w, lens, 10,
            plan.data_ptr(), scratch.data_ptr(), out.data_ptr(), normalise=True,
        )  # fmt: skip
        return out

    name = f"prefix_dcf {h}x{w}"
    assert _digest(name, run()) == _digest(name, run())


@pytest.mark.parametrize("dcf", ["none", "iterative"])
@pytest.mark.parametrize("size, width", [((32, 32), 6), ((33, 31), 4), ((96, 64), 3)])
def test_reconstruction_stage_repeats(dcf, size, width) -> None:
    """`NufftAdjointRecon` on a trajectory tensor; "none" is the control without tap phases."""
    from spectramr_io import gpu_stage

    b, c, spokes, samples = 2, 3, 48, 64
    g = torch.Generator().manual_seed(9)
    kspace = torch.randn((b, 2 * c, spokes, samples, 1), generator=g).cuda()
    traj = torch.stack([_spiral(spokes * samples, 2 + i).T for i in range(b)]).contiguous().cuda()
    options = {
        "kspace_key": "kspace", "keys": ["input"], "density_compensation": dcf,
        "dcf_iterations": 10, "grid_factor": 2, "kernel_width": width, "kbwidth": 2.34,
        "precision_mode": "single", "im_size": list(size), "trajectory_key": "traj",
        "trajectory_scale": 1.0,
    }  # fmt: skip

    def run() -> torch.Tensor:
        batch = {"kspace": {"data": kspace}, "traj": traj, "file_id": ["a", "b"]}
        out = dict(gpu_stage.stage("NufftAdjointRecon", batch, options).check())
        return torch.view_as_real(out["input"]["data"])

    name = f"recon {dcf} {size[0]}x{size[1]} J={width}"
    assert _digest(name, run()) == _digest(name, run())
