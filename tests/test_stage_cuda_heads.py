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


def _both(name, opts, entries, stamps):
    """The host-collated batch of stage `name` (a dataset-level stage) and the device batch."""
    import _heads_cases as H
    from spectramr_io import gpu_stage

    ids = [f"f{k}" for k in range(len(stamps))]
    host = []
    for k, st in enumerate(stamps):
        fields = {key: T.ScalarImage(tensor=v[k].clone()) for key, v in entries.items()}
        sub = T.Subject(**fields, **st, file_id=ids[k])
        host.append(nat.plane_stage_apply(_shell(name, opts), sub, overrides=dict(opts)))
    want = nat.plane_collate(host)
    batch = {k: v.cuda() for k, v in entries.items()}
    meta = [{"file_id": ids[k], **st} for k, st in enumerate(stamps)]
    dev = gpu_stage.stage(name, batch, opts, image=next(iter(entries)), meta=meta)
    for key in stamps[0]:
        want.pop(key, None)
    return H, {k: (v["data"] if isinstance(v, dict) else v) for k, v in want.items()}, dict(dev)


@GPU
@pytest.mark.parametrize("combine", [True, False])
@pytest.mark.parametrize("mode", ["complex_mean", "r2r"])
def test_repetition_target_stack_and_mean_are_bitwise(mode, combine) -> None:
    import _heads_cases as H

    x = H._nf(H._x((6, 3, 5, 4), torch.complex64))
    loo = "stack" if combine or mode == "r2r" else "include"
    st = [{"_g_order": [2, 0, 1], "_g_loo": loo, "_g_context": "c", "_combine": combine},
          {"_g_order": [0, 1, 2], "_g_loo": loo, "_g_context": "c", "_combine": combine}]  # fmt: skip
    opts = {"groups": ["_g"], "target_mode": mode, "public": "_g", "combine": "_combine"}
    _, want, dev = _both("RepetitionTarget", opts, {"_g": x}, st)
    assert set(dev) - {"_combine"} == set(want), (sorted(dev), sorted(want))
    for k, w in want.items():
        if torch.is_tensor(w):
            assert (tuple(dev[k].shape), dev[k].dtype) == (tuple(w.shape), w.dtype), k
            assert H.same_bits(dev[k], w), k


@GPU
def test_repetition_average_is_the_include_target() -> None:
    import _heads_cases as H
    from spectramr_io import gpu_stage

    x = H._x((6, 3, 5, 4), torch.complex64).cuda()
    meta = [{"_n": 3, "_g_order": [0, 1, 2], "_g_loo": "include"}] * 2
    for mode, tm in [("mean", "complex_mean"), ("phase_aligned", "phase_aligned_mean")]:
        a = gpu_stage.stage("RepetitionAverage", {"k": x}, {"mode": mode, "key": "k", "count": "_n"},
                            image="k", meta=meta)["k"]
        t = gpu_stage.stage("RepetitionTarget", {"_g": x}, {"groups": ["_g"], "target_mode": tm},
                            image="_g", meta=meta)["_g_target"]
        assert H.same_bits(a, t), mode
        ref = H.merge(x.cpu().numpy()[0], 3, mode == "phase_aligned")
        assert H.ulps(a[0].cpu(), torch.from_numpy(ref)) <= 1, mode
