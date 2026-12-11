"""SliceProfileTransform on CUDA (lane L9g) against the host stage, item by item, bitwise.

The device runs the host's float64 tap loop in its order with one rounding to float32, so the blurred
(and decimated) values are equal bit for bit, NaN/Inf positions included. Each item carries its own
affine, so its z spacing, its taps and its decimation ratio differ across the batch.
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
P = pytest.importorskip("spectramr.data.plane.project")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

NAME = "SliceProfileTransform"
ZS = [1.0, 1.5, 2.0]


def _affine(z):
    return torch.diag(torch.tensor([1.0, 1.25, z, 1.0], dtype=torch.float64))


def _x(b, dtype, seed=0, special=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((b, 2, 6, 5, 11), generator=g, dtype=torch.float64).to(dtype)
    if special:
        flat = x.view(-1)
        flat[3], flat[40], flat[77], flat[90] = float("nan"), float("inf"), -float("inf"), 1e-40
    return x


def _run(stage, entries, b):
    ids = [f"s{k}" for k in range(b)]
    host = []
    for k, fid in enumerate(ids):
        fields = {key: T.ScalarImage(tensor=v[k].clone(), affine=_affine(ZS[k]).numpy())
                  for key, v in entries.items()}  # fmt: skip
        with T.draw_scope(fid, pass_index=0, seed=13):
            host.append(stage(T.Subject(**fields, file_id=fid)))
    aff = torch.stack([_affine(ZS[k]) for k in range(b)])
    batch = {key: {"data": v.cuda(), "affine": aff} for key, v in entries.items()}
    dev = dict(gpu_stage.stage(NAME, batch | {"file_id": ids}, stage._plane_options()).check())
    return host, dev


def _data(v):
    return (v["data"] if isinstance(v, dict) else v).cpu()


@pytest.mark.parametrize("profile", ["sinc_gauss", "gauss", "shinnar_le_roux"])
@pytest.mark.parametrize("decimate", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_slice_profile_is_bitwise_the_host(profile, decimate, dtype):
    stage = P.SliceProfileTransform(profile=profile, slice_thickness_mm=4.0, decimate=decimate)
    entries = {"input": _x(3, dtype, special=True), "target": _x(3, dtype, seed=1)}
    host, dev = _run(stage, entries, 3)
    for k, h in enumerate(host):
        for key in entries:
            got, want = _data(dev[key])[k], h[key].data
            assert got.dtype == want.dtype and got.shape == want.shape, key
            assert torch.equal(got.isnan(), want.isnan()), f"{key} {k} NaN positions"
            fin = ~want.isnan()
            assert torch.equal(got[fin], want[fin]), f"{profile} {key} item {k}"
        if decimate:
            assert dev["slice_profile_ratio"][k] == h["slice_profile_ratio"]
            assert dev["slice_profile_z_axis"][k] == h["slice_profile_z_axis"]


def test_slice_profile_thinner_than_spacing_raises_as_host():
    stage = P.SliceProfileTransform(slice_thickness_mm=1.2)
    with pytest.raises(ValueError, match="thinner than the 1.5 mm slice spacing"):
        _run(stage, {"input": _x(2, torch.float32)}, 2)


def test_slice_profile_without_affine_raises():
    stage = P.SliceProfileTransform(keys=("input",))
    batch = {"input": _x(1, torch.float32).cuda(), "file_id": ["a"]}
    with pytest.raises(Exception, match="affine"):
        gpu_stage.stage(NAME, batch, stage._plane_options())
