"""The CUDA `_ResampleToReferenceTransform`: bitwise the host's crop/pad, type and affine."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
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
if gpu.available():
    from spectramr_io import gpu_stage
B = 3


def _shell(options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "_ResampleToReferenceTransform"

        def _plane_options(self):
            return dict(options)

    return Shell()


def _subjects(ref, seg, dtype):
    g = torch.Generator().manual_seed(1)
    out = []
    for k in range(B):
        a = np.eye(4)
        a[:3, :3] *= [0.9, 1.1 + k, 2.0]
        a[:3, 3] = [k, 2.0, -1.0]
        x = seed_specials(torch.randn((1, *ref), generator=g))
        s = (torch.randn((2, *seg), generator=g) * 9).to(dtype)
        if s.is_floating_point():
            seed_specials(s)
        out.append(T.Subject(input=T.ScalarImage(tensor=x, affine=a),
                             seg=T.LabelMap(tensor=s, affine=np.eye(4)), file_id=f"f{k}"))
    return out


@GPU
@pytest.mark.parametrize("ref,seg", [((6, 5, 3), (9, 4, 3)), ((6, 5, 3), (6, 5, 3)),
                                     ((7, 8, 1), (2, 3, 1)), ((4, 4, 4), (5, 9, 2))])  # fmt: skip
@pytest.mark.parametrize("dtype", [torch.int16, torch.float32, torch.uint8, torch.float64])
@pytest.mark.parametrize("crop_pad", [True, False])
def test_resample_to_reference_is_the_hosts(ref, seg, dtype, crop_pad) -> None:
    opts = {"name": "seg", "reference": "input", "crop_pad": crop_pad}
    subs = _subjects(ref, seg, dtype)
    given = nat.plane_collate(subs)
    host = [nat.plane_stage_apply(_shell(opts), s, overrides=dict(opts))
            for s in _subjects(ref, seg, dtype)]  # fmt: skip
    want = nat.plane_collate(host)
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    got = gpu_stage.stage("_ResampleToReferenceTransform", batch, opts, image="seg")["seg"]
    w = want["seg"]
    assert got["type"] == w["type"]
    assert_bitwise(got["data"], w["data"], "seg")
    a = got["affine"].cpu().numpy() if torch.is_tensor(got["affine"]) else got["affine"]
    assert np.array_equal(np.asarray(a).view(np.int64), np.asarray(w["affine"]).view(np.int64))
