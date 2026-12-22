"""The simulation Subject stages on CUDA (lane L9g) against the host stage, item by item.

Each stage runs on a device batch through ``gpu_stage.stage`` and on each item through the plane's
host stage with the same ``file_id``; the draws are the host's (planned from ``file_id`` on the
host), so the comparison is to the device bodies' stated tolerance (the twin chain's 5e-5 of the
peak, plus the FFT round trip) with NaN/Inf positions equal. Inputs carry NaN, +-Inf and
subnormal values where the stage accepts them.
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
from _device_parity import assert_nan_bytes, seed_specials

T = pytest.importorskip("spectramr.data.plane")
P = pytest.importorskip("spectramr.data.plane.project")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

RTOL = 5e-5


def _x(shape, b, dtype=torch.float32, seed=0, special=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((b, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    x = x.to(dtype)
    if special:
        flat = x.view(-1) if not dtype.is_complex else torch.view_as_real(x).view(-1)
        flat[3], flat[11], flat[17], flat[23] = float("nan"), float("inf"), -float("inf"), 1e-40
        seed_specials(x)
    return x


def _host(stage, entries, ids, image_keys, seed=13):
    out = []
    for k, fid in enumerate(ids):
        fields = {key: T.ScalarImage(tensor=v[k].clone()) for key, v in entries.items()
                  if key in image_keys}  # fmt: skip
        with T.draw_scope(fid, pass_index=0, seed=seed):
            out.append(stage(T.Subject(**fields, file_id=fid)))
    return out


def _image(v):
    eye = torch.eye(4, dtype=torch.float64).expand(v.shape[0], 4, 4).clone()
    return {"data": v.cuda(), "affine": eye, "type": ["intensity"] * v.shape[0]}


def _device(name, stage, entries, ids, check=True):
    batch = {k: _image(v) for k, v in entries.items()} | {"file_id": list(ids)}
    res = gpu_stage.stage(name, batch, stage._plane_options())
    if not check:
        return res
    out = dict(res.check())
    return {k: v["data"] if isinstance(v, dict) and "data" in v else v for k, v in out.items()}


def _close(got, want, what):
    got, want = got.cpu(), want.cpu()
    assert got.shape == want.shape and got.dtype == want.dtype, what
    assert_nan_bytes(got, want, what)
    gr = torch.view_as_real(got) if got.is_complex() else got
    wr = torch.view_as_real(want) if want.is_complex() else want
    fin = wr.isfinite()
    assert torch.equal(gr.isinf(), wr.isinf()) and torch.equal(gr[~fin & ~wr.isnan()],
                                                                 wr[~fin & ~wr.isnan()]), what
    peak = wr[fin].abs().max().clamp_min(1e-30)
    err = (gr[fin] - wr[fin]).abs().max() / peak
    assert err <= RTOL, f"{what}: max |diff| / peak {float(err):.3g}"


S2R_AXES = [
    ("gibbs", {}),
    ("rigid_motion", {}),
    ("spike", {}),
    ("b0", {}),
    ("gradient_delay", {}),
]


@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32])
@pytest.mark.parametrize("axis, kwargs", S2R_AXES)
@pytest.mark.parametrize("b", [1, 3])
def test_sim2rank_matches_the_host(axis, kwargs, dtype, b):
    stage = P.Sim2RankDegradationTransform(
        axis=axis, theta=(0.2, 0.9), phase_encode_axis=-1, axis_kwargs=kwargs, run_seed=13
    )
    ids = [f"s{k}" for k in range(b)]
    x = _x((2, 16, 12, 1), b, dtype)
    if dtype == torch.float32:
        x = x.abs()
    host = _host(stage, {"input": x}, ids, {"input"})
    # The collate's image dict: gradient_delay reads voxel_mm from the input's host affine.
    image = {"data": x.cuda(), "affine": torch.eye(4, dtype=torch.float64).repeat(b, 1, 1),
             "type": ["intensity"] * b}  # fmt: skip
    batch = {"input": image, "file_id": list(ids)}
    dev = gpu_stage.stage("Sim2RankDegradationTransform", batch, stage._plane_options()).check()
    for k in range(b):
        _close(dev["input"]["data"][k], host[k]["input"].data, f"{axis} item {k}")


def test_sim2rank_non_finite_positions():
    stage = P.Sim2RankDegradationTransform(axis="gibbs", theta=0.7, phase_encode_axis=-1, run_seed=13)
    ids = ["n0", "n1"]
    x = _x((2, 16, 12, 1), 2, torch.complex64, special=True)
    host = _host(stage, {"input": x}, ids, {"input"})
    dev = _device("Sim2RankDegradationTransform", stage, {"input": x}, ids)
    for k in range(2):
        _close(dev["input"][k], host[k]["input"].data, f"non-finite item {k}")


def test_sim2rank_negative_input_raises_the_host_message():
    stage = P.Sim2RankDegradationTransform(axis="gibbs", theta=0.5, phase_encode_axis=-1, run_seed=13)
    x = _x((1, 8, 8, 1), 2)
    res = _device("Sim2RankDegradationTransform", stage, {"input": x}, ["a", "b"], check=False)
    with pytest.raises(ValueError, match="negative values"):
        res.check()


def _twin(chain):
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    def make(size):
        flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
        flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
        return DigitalTwinSimulator(im_size=size, marker_type="none", mask_axis="phase",
                                    phase_encode_axis=-2, **flags)  # fmt: skip

    return P.DigitalTwinDegradation(TwinProvider(make, size=(16, 12)), pe_axis="W", run_seed=13)


TWIN_CHAINS = [
    ("b0", "eddy_current", "chemical_shift"),
    ("motion", "gibbs"),
    ("spike_noise", "rf_zipper"),
]


@pytest.mark.parametrize("chain", TWIN_CHAINS)
@pytest.mark.parametrize("b", [1, 3])
def test_digital_twin_matches_the_host(chain, b):
    stage = _twin(chain)
    ids = [f"t{k}" for k in range(b)]
    k = _x((4, 16, 12, 2), b)
    host = _host(stage, {"kspace": k}, ids, {"kspace"})
    dev = _device("DigitalTwinDegradation", stage, {"kspace": k}, ids)
    for j in range(b):
        _close(dev["input"][j], host[j]["input"].data, f"{chain} item {j}")
        assert torch.equal(dev["target"][j].cpu(), host[j]["target"].data)
