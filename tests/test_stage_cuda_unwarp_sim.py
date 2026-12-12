"""HardwareUnwarp on CUDA (lane L9g) against the host stage, item by item.

The device evaluates the host's float64 field in its sum order, but its powers are CUDA's ``pow``
(the host's libm), so the displacement agrees to 1e-12 of its peak and the image within the
float32 grid's rounding, 1e-5 of the peak (REPIN.md); NaN/Inf positions match.
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from _device_parity import assert_nan_bytes, seed_specials  # noqa: E402

T = pytest.importorskip("spectramr.data.plane")
P = pytest.importorskip("spectramr.data.plane.project")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

NAME = "HardwareUnwarp"
AFFINES = [
    np.array([[1.9, 0.2, 0.0, -4.0], [-0.15, 1.4, 0.1, 3.0], [0.0, -0.1, 2.5, -6.0], [0, 0, 0, 1.0]]),
    np.diag([1.0, 1.2, 2.0, 1.0]),
    np.array([[1.1, 0.0, 0.1, 2.0], [0.0, 0.9, 0.0, -1.0], [0.05, 0.0, 1.7, 0.5], [0, 0, 0, 1.0]]),
]


@pytest.fixture
def artifact(tmp_path):
    from spectramr.data.hardware_warp_artifacts import identity_artifact, write_artifact

    a = identity_artifact(min_degree=2, max_degree=3, ball_radius_mm=60.0, basis_points_per_axis=6,
                          unit_id="unit", software_version="v1", center_mm=(1.0, -2.0, 3.0))  # fmt: skip
    a["coeffs"] = [40.0 * (i + 1) * (-1) ** i / len(a["coeffs"]) for i in range(len(a["coeffs"]))]
    return write_artifact(a, tmp_path / "warp.json")


def _x(b, dtype, shape=(2, 7, 6, 5), special=False):
    g = torch.Generator().manual_seed(0)
    x = torch.randn((b, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.randn((b, *shape), generator=g, dtype=torch.float64))
    x = x.to(dtype)
    if special:
        flat = torch.view_as_real(x).view(-1) if dtype.is_complex else x.view(-1)
        flat[11], flat[60], flat[123], flat[170] = float("nan"), float("inf"), -float("inf"), 1e-40
        seed_specials(x)
    return x


def _run(stage, x):
    b = x.shape[0]
    ids = [f"u{k}" for k in range(b)]
    host = []
    for k, fid in enumerate(ids):
        img = T.ScalarImage(tensor=x[k].clone(), affine=AFFINES[k].copy())
        with T.draw_scope(fid, pass_index=0, seed=13):
            host.append(stage(T.Subject(input=img, file_id=fid)))
    aff = torch.stack([torch.as_tensor(AFFINES[k]) for k in range(b)])
    batch = {"input": {"data": x.cuda(), "affine": aff, "type": ["intensity"] * b}, "file_id": ids}
    dev = dict(gpu_stage.stage(NAME, batch, stage._plane_options()).check())
    return host, dev


def _close(got, want, rtol, what):
    got = got.cpu()
    assert got.shape == want.shape and got.dtype == want.dtype, what
    gr = torch.view_as_real(got) if got.is_complex() else got
    wr = torch.view_as_real(want) if want.is_complex() else want
    assert_nan_bytes(got, want, what)
    fin = wr.isfinite()
    peak = wr[fin].abs().max().clamp_min(1e-30)
    err = (gr[fin] - wr[fin]).abs().max() / peak
    assert err <= rtol, f"{what}: {float(err):.3g}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float64, torch.complex128])
@pytest.mark.parametrize("jacobian", [False, True])
def test_unwarp_matches_host(artifact, dtype, jacobian):
    stage = P.HardwareUnwarp(artifact, apply_jacobian=jacobian)
    host, dev = _run(stage, _x(3, dtype, special=True))
    key = stage.displacement_key
    for k, h in enumerate(host):
        _close(dev["input"]["data"][k], h["input"].data, 1e-5, f"{dtype} image {k}")
        _close(dev[key]["data"][k], h[key].data, 1e-12, f"{dtype} displacement {k}")
        assert torch.equal(dev[key]["affine"][k].cpu().double(), torch.as_tensor(AFFINES[k]))
