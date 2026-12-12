"""SimulateULFFromQMaps on CUDA (lane L9g) against the host stage, item by item.

The draws are the host's (stream seeds and tone uniforms planned from each item's ``file_id``;
normals drawn on the device at the host's counters), so the comparison is the FFT pair and
CUDA's ``expf`` against the host's: 1e-5 of each render's peak (REPIN.md). The T1 median check
runs on the device and raises the host's units text, byte for byte.
"""

from __future__ import annotations

import contextlib

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
from _device_parity import assert_nan_bytes  # noqa: E402

T = pytest.importorskip("spectramr.data.plane")
P = pytest.importorskip("spectramr.data.plane.project")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

NAME = "SimulateULFFromQMaps"
RTOL = 1e-5


def _maps(b, dtype=torch.float32, shape=(1, 16, 12, 3), t1_scale=1000.0):
    g = torch.Generator().manual_seed(4)
    pd = torch.rand((b, *shape), generator=g, dtype=torch.float64)
    t1 = 300.0 + t1_scale * torch.rand((b, *shape), generator=g, dtype=torch.float64)
    t2 = 40.0 + 80.0 * torch.rand((b, *shape), generator=g, dtype=torch.float64)
    return {"pd": pd.to(dtype), "t1": t1.to(dtype), "t2": t2.to(dtype)}


def _run(stage, maps):
    b = next(iter(maps.values())).shape[0]
    ids = [f"q{k}" for k in range(b)]
    host = []
    for k, fid in enumerate(ids):
        fields = {key: T.ScalarImage(tensor=v[k].clone()) for key, v in maps.items()}
        with T.draw_scope(fid, pass_index=0, seed=13):
            host.append(stage(T.Subject(**fields, file_id=fid)))
    eye = torch.eye(4, dtype=torch.float64).expand(b, 4, 4).clone()
    batch = {key: {"data": v.cuda(), "affine": eye, "type": ["intensity"] * b}
             for key, v in maps.items()}  # fmt: skip
    res = gpu_stage.stage(NAME, batch | {"file_id": ids}, stage._plane_options())
    return host, res


def _close(got, want, what):
    got = got.cpu()
    assert got.shape == want.shape and got.dtype == want.dtype, what
    assert_nan_bytes(got, want, what)
    fin = want.isfinite()
    err = (got[fin] - want[fin]).abs().max() / want[fin].abs().max().clamp_min(1e-30)
    assert err <= RTOL, f"{what}: {float(err):.3g}"


@pytest.mark.parametrize("noise, emi", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("b", [1, 3])
def test_ulf_matches_host(noise, emi, dtype, b):
    stage = P.SimulateULFFromQMaps(3.0, enable_noise=noise, enable_emi=emi, run_seed=7)
    host, res = _run(stage, _maps(b, dtype))
    dev = dict(res.check())
    for k, h in enumerate(host):
        for key in ("input", "target"):
            _close(dev[key]["data"][k], h[key].data, f"{key} {k} noise={noise} emi={emi}")
            eye = torch.eye(4, dtype=torch.float64)
            assert torch.equal(dev[key]["affine"][k].cpu().double(), eye)


def test_ulf_units_check_raises_the_host_text():
    # A non-default T1 key: the text names the item's own key, and the median comes from aux.
    stage = P.SimulateULFFromQMaps(3.0, enable_noise=False, t1_map="t1_s")
    maps = _maps(2, t1_scale=1.0)
    maps["t1_s"] = maps.pop("t1") / 1000.0  # seconds
    with pytest.raises(ValueError) as host:
        _run(stage, maps)
    eye = torch.eye(4, dtype=torch.float64).expand(2, 4, 4).clone()
    batch = {key: {"data": v.cuda(), "affine": eye} for key, v in maps.items()}
    res = gpu_stage.stage(NAME, batch | {"file_id": ["q0", "q1"]}, stage._plane_options())
    with pytest.raises(ValueError) as dev:
        res.check()
    assert str(dev.value) == str(host.value)
    # The deferred check formats the same text from the status record's aux and the item options.
    for _ in range(4):
        with contextlib.suppress(ValueError):
            gpu.check()
    gpu_stage.stage(NAME, batch | {"file_id": ["q0", "q1"]}, stage._plane_options())
    with pytest.raises(ValueError) as deferred:
        gpu.check()
    assert str(deferred.value) == str(host.value)
