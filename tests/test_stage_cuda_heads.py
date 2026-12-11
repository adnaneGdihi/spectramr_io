"""L9f stages beyond the batch contract: the device's data-check status and refusals, and the
host `PhaseResidualTransform` against a NumPy statement of the owner's intended low-pass."""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from spectramr_io import gpu  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _reference(z, k):
    """The intended residual of complex `z` (C, X, Y, Z) in float64."""
    m = np.abs(z)
    u = np.where(m == 0, 1.0 + 0j, z / np.where(m == 0, 1, m))
    p = k // 2
    pad = np.pad(u, ((0, 0), (p, p), (p, p), (0, 0)))
    s = np.zeros_like(u)
    for dx in range(k):
        for dy in range(k):
            s += pad[:, dx : dx + z.shape[1], dy : dy + z.shape[2], :]
    d = np.angle(z) - np.angle(s)
    return np.where(d > np.pi, d - 2 * np.pi, np.where(d <= -np.pi, d + 2 * np.pi, d))


@pytest.mark.parametrize("dtype", [torch.complex128, torch.float64])
def test_phase_residual_is_the_intended_box_low_pass(dtype) -> None:
    g = torch.Generator().manual_seed(4)
    x = torch.randn((4, 7, 6, 2), generator=g, dtype=torch.float64)
    x = torch.complex(x[:2], x[2:]) if dtype.is_complex else x
    st = _shell("PhaseResidualTransform", {"kernel_size": 3, "keys": ["input"], "output_key": "pr"})
    out = st(T.Subject(input=T.ScalarImage(tensor=x.clone()), file_id="f"))["pr"].data
    z = x.numpy() if dtype.is_complex else (x[:2] + 1j * x[2:]).numpy()
    assert tuple(out.shape) == (2, 7, 6, 2)
    np.testing.assert_allclose(out.numpy(), _reference(z, 3), rtol=0, atol=1e-12)


@GPU
def test_a_moved_extent_raises_the_status() -> None:
    from spectramr_io import gpu_stage

    ext = torch.tensor([[0, 0, 0, 6, 5, 1], [1, 0, 0, 6, 5, 1]], device="cuda")
    batch = {"input": torch.zeros((2, 1, 6, 5, 1), device="cuda"), "acquired_extent": ext}
    res = gpu_stage.stage("RefuseSpatialAugmentationOfPaddedSlice", batch, {},
                          meta=[{"file_id": "a"}, {"file_id": "b"}])  # fmt: skip
    with pytest.raises(ValueError, match="b: its acquisition is not the grid"):
        res.check()


@GPU
def test_a_pair_outside_the_channels_raises_by_name() -> None:
    from spectramr_io import gpu_stage

    batch = {"input": torch.zeros((2, 3, 4, 4, 1), device="cuda")}
    opts = {"key": "input", "pair": "_pair", "into": ["va", "vb"]}
    with pytest.raises(IndexError, match="not two channels"):
        gpu_stage.stage("ContrastViews", batch, opts, meta=[{"_pair": [0, 3]}, {"_pair": [0, 1]}])
