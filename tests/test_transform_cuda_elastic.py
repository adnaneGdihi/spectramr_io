"""The CUDA (Random)ElasticDeformation against the host stage, bitwise (``--features cuda``).

The host reference is the plane's stage (lane 4's separable ``Field::map``); the device sums the
displacement in the same order with correctly rounded float64 steps, so float32 outputs agree
exactly, non-finite voxels included.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import (  # noqa: F401
    assert_bitwise,
    assert_close,
    assert_nan_bytes,
    seed_specials,
)

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
ROOT = 13
OP = "RandomElasticDeformation"
AFFINE = np.array([[1.2, 0, 0, -3.0], [0, 0.9, 0, 4.5], [0, 0, 2.0, 1.0], [0, 0, 0, 1]])


def _vol(shape, poison=False):
    g = torch.Generator().manual_seed(sum(shape))
    v = seed_specials(torch.rand(shape, generator=g, dtype=torch.float32) + 0.05)
    if poison:
        v[0, 0, 3, 4, 0] = float("nan")
        v[-1, -1, -1, 2, -1] = float("inf")
        v[-1, 0, 1, 1, 0] = float("-inf")
    return v


def _host(stage, v, sample, affine):
    img = T.ScalarImage(tensor=v.clone(), affine=affine)
    s = T.Subject(input=img, file_id=sample, slice_index=0)
    with T.draw_scope(sample, pass_index=0, seed=ROOT):
        return stage(s)["input"].data.numpy()


def _random(control=7, disp=7.5, interp="linear"):
    from spectramr_io.subjects.elastic import RandomElasticDeformation

    return RandomElasticDeformation(control, disp, image_interpolation=interp)


def _device(name, stage, v, affine, samples):
    items = [dict(stage._plane_options(), affine=affine) for _ in samples]
    seeds = [nat.plane_draw_seed(ROOT, 0, s, OP, "0") for s in samples]
    kw = {"seeds": seeds} if name == OP else {}
    return gpu.transform(name, v.cuda(), items, **kw).cpu().numpy()


def _same(dev, host):
    assert_nan_bytes(dev, host, "elastic")
    fin = ~np.isnan(host)
    bad = int((dev[fin] != host[fin]).sum())
    err = float(np.abs(dev[fin] - host[fin]).max()) if fin.any() else 0.0
    print(f"{bad} voxels not bitwise, max abs {err:.3e}")
    assert bad == 0


@GPU
@pytest.mark.parametrize("shape", [(2, 1, 40, 36, 12), (1, 2, 33, 17, 9), (1, 1, 48, 40, 1)])
@pytest.mark.parametrize("interp", ["linear", "nearest"])
@pytest.mark.parametrize("affine", [np.eye(4), AFFINE], ids=["eye", "spaced"])
@pytest.mark.parametrize("poison", [False, True])
def test_random_elastic_is_bitwise_the_host_stage(shape, interp, affine, poison) -> None:
    stage = _random(interp=interp)
    v = _vol(shape, poison)
    samples = [f"p{k}" for k in range(shape[0])]
    host = np.stack([_host(stage, v[k], s, affine) for k, s in enumerate(samples)])
    _same(_device(OP, stage, v, affine, samples), host)


@GPU
def test_the_deterministic_twin_and_its_inverse_are_bitwise() -> None:
    from spectramr_io.subjects.elastic import ElasticDeformation

    rng = np.random.default_rng(3)
    cp = rng.uniform(-4, 4, (6, 5, 7, 3))
    v = _vol((1, 1, 30, 26, 14))
    for invert in (False, True):
        stage = ElasticDeformation(cp, (5.0, 5.0, 5.0))
        stage.invert_transform = invert
        host = _host(stage, v[0], "p0", np.eye(4))[None]
        _same(_device("ElasticDeformation", stage, v, np.eye(4), ["p0"]), host)


@GPU
def test_zero_displacement_copies_and_bspline_is_refused() -> None:
    v = _vol((1, 1, 16, 16, 8))
    got = _device(OP, _random(disp=0.0), v, np.eye(4), ["p0"])
    np.testing.assert_array_equal(got, v.numpy())
    with pytest.raises(NotImplementedError, match="B-spline image interpolation"):
        _device(OP, _random(interp="bspline"), v, np.eye(4), ["p0"])


@GPU
def test_the_device_elastic_never_syncs() -> None:
    stage = _random()
    v = _vol((2, 1, 32, 32, 16)).cuda()
    items = [dict(stage._plane_options()) for _ in range(2)]
    seeds = [nat.plane_draw_seed(ROOT, 0, f"p{k}", OP, "0") for k in range(2)]
    gpu.transform(OP, v, items, seeds=seeds)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = gpu.transform(OP, v, items, seeds=seeds)
        b = gpu.transform(OP, v, items, seeds=seeds)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(a, b, "repeat")
