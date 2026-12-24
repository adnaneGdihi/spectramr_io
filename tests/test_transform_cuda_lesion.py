"""SyntheticLesionTransform on CUDA (`--features cuda` wheel) against the host stage.

The host reference is the plane stage on each item (`seed` set, so the lesions come from the
seeded stream on both sides; no `brain_mask`, default acquisition metadata). The output is the
min-max normalised signal, so its peak is 1; the device is held at `RTOL` of that peak (the
blob's float64 `exp` is CUDA's against libm, and the float32 chain is the host's order), with
NaN positions and bytes and infinities exact.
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
NAME = "SyntheticLesionTransform"


def _stage(seed, n_lesions=3, lesion_type="wmh"):
    from spectramr.data.plane.project.synthetic_lesion import SyntheticLesionTransform

    return SyntheticLesionTransform(
        lesion_type=lesion_type, n_lesions=n_lesions, keys=("input",), seed=seed
    )


def _host(stage, v):
    s = T.Subject(input=T.ScalarImage(tensor=v.clone()), file_id="p0", slice_index=0)
    with T.draw_scope("p0", pass_index=0, seed=13):
        return stage(s)["input"].data.numpy()


def _vol(shape, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    return seed_specials(torch.rand(shape, generator=g, dtype=torch.float32) * 900.0 + 10.0)


RTOL = 2.5e-7  # 1.79e-7 is the largest error of 1632 items over five shapes (V100)


def _compare(v, stages, rtol=RTOL):
    host = np.stack([_host(st, v[k]) for k, st in enumerate(stages)])
    items = [st._plane_options() for st in stages]
    got = gpu.transform(NAME, v.cuda(), items).cpu().numpy()
    fin = np.isfinite(host)
    err = float(np.abs(got[fin] - host[fin]).max()) if fin.any() else 0.0
    print(f"lesion {tuple(v.shape)}: max abs {err:.3e}")
    assert_close(got, host, rtol, "lesion")


@GPU
@pytest.mark.parametrize(
    "shape",
    [(2, 1, 40, 36, 12), (1, 1, 33, 17, 9), (3, 1, 64, 48, 1), (4, 1, 96, 80, 24), (2, 1, 17, 129, 5)],
)
@pytest.mark.parametrize("lesion_type", ["wmh", "stroke_acute", "tumour_core", "edema"])
@pytest.mark.parametrize("n_lesions", [1, 7])
def test_device_matches_host(shape, lesion_type, n_lesions) -> None:
    v = _vol(shape)
    _compare(v, [_stage(5 + k, n_lesions, lesion_type) for k in range(shape[0])])


@GPU
def test_non_finite_input_lands_where_the_host_puts_it() -> None:
    v = _vol((3, 1, 24, 20, 10), 1)
    v[0, 0, 1, 2, 3] = float("nan")
    v[1, 0, 2, 2, 2] = float("inf")
    v[2, 0, 0, 0, 0] = float("-inf")
    _compare(v, [_stage(11 + k) for k in range(3)])


@GPU
def test_items_without_a_seed_are_refused() -> None:
    v = _vol((1, 1, 8, 8, 4)).cuda()
    with pytest.raises(ValueError, match="seed"):
        gpu.transform(NAME, v, [_stage(None)._plane_options()])
