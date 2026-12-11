"""RandomB0Distortion on CUDA (lane L9g) against the host stage, item by item, bitwise.

Each item's field is the host's own (planned from its stage stream key), and the device sampler
is the host's float32 trilinear rule in its tap order, so the warped images are equal bit for bit,
NaN/Inf positions included, for float32, complex64 and label images.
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

NAME = "RandomB0Distortion"
SEED = 13


def _x(b, dtype, shape=(2, 17, 12, 3), seed=0, special=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((b, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    x = x.to(dtype)
    if special:
        flat = torch.view_as_real(x).view(-1) if dtype.is_complex else x.view(-1)
        flat[5], flat[50], flat[99], flat[140] = float("nan"), float("inf"), -float("inf"), 1e-40
    return x


def _run(stage, entries, b, labels=()):
    ids = [f"b{k}" for k in range(b)]
    host = []
    for k, fid in enumerate(ids):
        kind = {key: (T.LabelMap if key in labels else T.ScalarImage) for key in entries}
        fields = {key: kind[key](tensor=v[k].clone()) for key, v in entries.items()}
        with T.draw_scope(fid, pass_index=0, seed=SEED):
            host.append(stage(T.Subject(**fields, file_id=fid)))
    eye = torch.eye(4, dtype=torch.float64).expand(b, 4, 4).clone()
    batch = {key: {"data": v.cuda(), "affine": eye,
                   "type": ["label" if key in labels else "intensity"] * b}
             for key, v in entries.items()}  # fmt: skip
    seeds = [nat.plane_draw_seed(SEED, 0, f, NAME, "0") for f in ids]
    dev = dict(gpu_stage.stage(NAME, batch | {"file_id": ids}, stage._plane_options(),
                               seeds=seeds).check())  # fmt: skip
    return host, {k: v["data"].cpu() if isinstance(v, dict) else v for k, v in dev.items()}


def _bitwise(got, want, what):
    assert got.shape == want.shape and got.dtype == want.dtype, what
    gr = torch.view_as_real(got) if got.is_complex() else got
    wr = torch.view_as_real(want) if want.is_complex() else want
    assert torch.equal(gr.isnan(), wr.isnan()), f"{what}: NaN positions"
    assert torch.equal(gr.nan_to_num(0.0, 1e30, -1e30), wr.nan_to_num(0.0, 1e30, -1e30)), what


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("b", [1, 3])
def test_b0_is_bitwise_the_host(dtype, b):
    stage = P.RandomB0Distortion(max_displacement=2.0, p=1.0)
    entries = {"input": _x(b, dtype, special=True), "target": _x(b, dtype, seed=1)}
    host, dev = _run(stage, entries, b)
    for k, h in enumerate(host):
        for key in entries:
            _bitwise(dev[key][k], h[key].data, f"{dtype} {key} {k}")


def test_b0_warps_labels_and_respects_exclude():
    stage = P.RandomB0Distortion(max_displacement=3.0, p=1.0, exclude=["target"])
    entries = {"input": _x(2, torch.float32), "target": _x(2, torch.float32, seed=1),
               "mask": (_x(2, torch.float32, shape=(1, 17, 12, 3), seed=2) > 0).float()}
    host, dev = _run(stage, entries, 2, labels=("mask",))
    for k, h in enumerate(host):
        for key in entries:
            _bitwise(dev[key][k], h[key].data, f"{key} {k}")


def test_b0_depth_one():
    stage = P.RandomB0Distortion(max_displacement=1.0, p=1.0)
    host, dev = _run(stage, {"input": _x(2, torch.float32, shape=(1, 9, 8, 1))}, 2)
    for k, h in enumerate(host):
        _bitwise(dev["input"][k], h["input"].data, f"depth-one {k}")
