"""The NUFFT simulation Subject stages on CUDA (lane L9g) against the host stage, item by item.

``NonCartesianSimulationTransform`` (forward NUFFT, the item's noise, weighted adjoint) and
``MRFSpiralTrajectorySimulation`` (the Toeplitz normal operator) run on a device batch through
``gpu_stage.stage`` and on each item through the plane's host stage under the same draw scope. The
NUFFT and the FFTs reorder sums, so the comparison is to 1e-4 of the peak (REPIN.md), with NaN/Inf
positions equal; the trajectory and DCF tables are bitwise.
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

RTOL = 1e-4
SEED = 13


def _x(shape, b, dtype=torch.float32, seed=0, special=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((b, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    x = x.to(dtype)
    if special:
        flat = x.view(-1) if not dtype.is_complex else torch.view_as_real(x).view(-1)
        flat[5] = 1e-40
    return x


def _close(got, want, what, rtol=RTOL):
    got, want = got.cpu(), want.cpu()
    assert got.shape == want.shape and got.dtype == want.dtype, (what, got.shape, want.shape)
    gr = torch.view_as_real(got) if got.is_complex() else got
    wr = torch.view_as_real(want) if want.is_complex() else want
    assert torch.equal(gr.isnan(), wr.isnan()), f"{what}: NaN positions"
    assert torch.equal(gr.isinf(), wr.isinf()), f"{what}: Inf positions"
    fin = wr.isfinite()
    if not fin.any():
        return
    peak = wr[fin].abs().max().clamp_min(1e-30)
    err = (gr[fin] - wr[fin]).abs().max() / peak
    assert err <= rtol, f"{what}: max |diff| / peak {float(err):.3g}"


def _run(name, stage, x, ids, seeds=None):
    host = []
    for k, fid in enumerate(ids):
        with T.draw_scope(fid, pass_index=0, seed=SEED):
            host.append(stage(T.Subject(input=T.ScalarImage(tensor=x[k].clone()), file_id=fid)))
    eye = torch.eye(4, dtype=torch.float64).expand(len(ids), 4, 4).clone()
    batch = {"input": {"data": x.cuda(), "affine": eye}, "file_id": list(ids)}
    dev = dict(gpu_stage.stage(name, batch, stage._plane_options(), seeds=seeds).check())
    return host, {k: v["data"] if isinstance(v, dict) and "data" in v else v for k, v in dev.items()}


NC = "NonCartesianSimulationTransform"


@pytest.mark.parametrize("pattern", ["radial", "spiral"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("b", [1, 3])
def test_noncartesian_matches_host(pattern, dtype, b):
    stage = P.NonCartesianSimulationTransform(pattern=pattern, acceleration=4.0)
    x = _x((2, 16, 12, 2), b, dtype, special=True)
    ids = [f"nc{k}" for k in range(b)]
    host, dev = _run(NC, stage, x, ids)
    for k, h in enumerate(host):
        _close(dev["input"][k], h["input"].data, f"{pattern} input {k}")
        _close(dev["measured_kspace"][k], torch.as_tensor(h["measured_kspace"]), f"kspace {k}")
        assert torch.equal(dev["trajectory"][k].cpu(), torch.as_tensor(h["trajectory"]))
        assert torch.equal(dev["dcf"][k].cpu(), torch.as_tensor(h["dcf"]))
        assert torch.equal(dev["target"][k].cpu(), x[k])


def test_noncartesian_noise_is_the_host_stream():
    stage = P.NonCartesianSimulationTransform(
        pattern="radial", acceleration=2.0, enable_noise=True, noise_level=0.05
    )
    ids = ["n0", "n1"]
    seeds = [nat.plane_draw_seed(SEED, 0, f, NC, "0") for f in ids]
    x = _x((1, 16, 16, 1), 2)
    host, dev = _run(NC, stage, x, ids, seeds=seeds)
    for k, h in enumerate(host):
        _close(dev["measured_kspace"][k], torch.as_tensor(h["measured_kspace"]), f"noisy {k}")
        _close(dev["input"][k], h["input"].data, f"noisy input {k}")


def test_noncartesian_nonfinite_positions_match():
    stage = P.NonCartesianSimulationTransform(pattern="radial", acceleration=4.0)
    x = _x((1, 16, 12, 1), 2)
    x[0, 0, 3, 4, 0] = float("nan")
    x[1, 0, 5, 6, 0] = float("inf")
    host, dev = _run(NC, stage, x, ["f0", "f1"])
    for k, h in enumerate(host):
        _close(dev["input"][k], h["input"].data, f"non-finite {k}")


def test_noncartesian_noise_without_seeds_raises():
    stage = P.NonCartesianSimulationTransform(enable_noise=True, noise_level=0.1)
    batch = {"input": _x((1, 16, 12, 1), 1).cuda(), "file_id": ["a"]}
    with pytest.raises(Exception, match="seeds"):
        gpu_stage.stage(NC, batch, stage._plane_options())


MRF = "MRFSpiralTrajectorySimulation"


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float64])
@pytest.mark.parametrize("b", [1, 4])
def test_mrf_spiral_matches_host(dtype, b):
    stage = P.MRFSpiralTrajectorySimulation(
        schedule="golden_angle", n_timepoints=20, seed=3, frames_per_input=6
    )
    x = _x((2, 16, 16, 2), b, dtype, special=True)
    host, dev = _run(MRF, stage, x, [f"m{k}" for k in range(b)])
    for k, h in enumerate(host):
        _close(dev["input"][k], h["input"].data, f"mrf input {k}")
        assert torch.equal(dev["target"][k].cpu(), x[k])
