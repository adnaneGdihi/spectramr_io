"""rigid_motion's two device routes (fused column kernel, cuBLAS CGEMM): each against the host,
NaN and +-Inf where the host puts them, and the route stamped in ``gpu.provenance``."""

from __future__ import annotations

import pytest
from test_degrade_cuda import GPU, REG, SEED, _host, _poison, _x, assert_nonfinite_match

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402
from _device_parity import assert_bitwise, assert_close  # noqa: E402

torch = pytest.importorskip("torch")
# One shape per route: the GEMM route starts at GEMM_MIN_H phase-encode lines (odd width, odd H).
ROUTES = {"fused st_rigid_cols": (2, 3, 64, 48), "render + cuBLAS CGEMM": (1, 2, 641, 37)}


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_each_route_matches_the_host(route, dtype) -> None:
    gpu.init()
    shape = ROUTES[route]
    assert gpu.provenance(shape)["rigid_route"] == route
    x = _x(shape, dtype)
    ref = _host("rigid_motion", x, 0.6, {})
    got = gpu.degrade(REG, "rigid_motion", torch.from_numpy(x).cuda(), 0.6, SEED).cpu().numpy()
    assert_close(got, ref, 2e-5, route)


@GPU
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_each_route_puts_non_finite_values_where_the_host_does(route) -> None:
    gpu.init()
    x = _poison(_x(ROUTES[route], "complex64"))
    ref = _host("rigid_motion", x, 0.6, {})
    got = gpu.degrade(REG, "rigid_motion", torch.from_numpy(x).cuda(), 0.6, SEED).cpu().numpy()
    assert_nonfinite_match(got, ref, 2e-5)


@GPU
def test_the_gemm_route_is_deterministic() -> None:
    gpu.init()
    x = torch.from_numpy(_x(ROUTES["render + cuBLAS CGEMM"], "complex64")).cuda()
    a = gpu.degrade(REG, "rigid_motion", x, 0.6, SEED)
    b = gpu.degrade(REG, "rigid_motion", x, 0.6, SEED)
    assert_bitwise(a, b, "gemm route")


@GPU
def test_provenance_names_the_cublas_pins() -> None:
    gpu.init()
    p = gpu.provenance()
    assert "libcublas.so" in p["cublas"] and "nvidia" in p["cublas"]
    assert p["cublas_math"] == "pedantic, atomics not allowed"
