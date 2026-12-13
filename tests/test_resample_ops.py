"""The ``resample:*`` ops on their host owners, through ``dispatch.op``: the owners' goldens,
``F.interpolate`` and ``F.grid_sample`` (bitwise on torch's AVX2/AVX-512 kernels), the batch fold,
and the refusals (unknown mode, CUDA, grad; ``area`` is in ``test_area.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
F = torch.nn.functional
from spectramr_io import coverage, dispatch  # noqa: E402

GOLD = Path(__file__).parent / "goldens"
NAMES = {0: "nearest", 1: "linear", 2: "bspline"}
FUSED = torch.backends.cpu.get_cpu_capability() != "DEFAULT"  # torch's unfused kernel differs
needs_fused = pytest.mark.skipif(not FUSED, reason="torch's unfused DEFAULT kernel")


def _grid_cases():
    with np.load(GOLD / "interp_golden.npz") as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        cs = [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in ids]
    return [c for c in cs if int(c["kind"]) in (0, 1) and int(c["interp"]) < 2]


def _kw(c):
    from spectramr_io import affine_py_inverse

    kw = dict(
        src_grid=[float(v) for v in c["src"]],
        dst_grid=[float(v) for v in c["dst"]],
        interpolation=NAMES[int(c["interp"])],
        default=float(c["default"]),
    )
    if int(c["kind"]) == 1:
        a = [float(v) for v in c["affine"]]
        kw["chain"] = [affine_py_inverse(a[0:3], a[3:6], a[6:9], a[9:12])]
    return kw


def _x(c):
    want = c["out"]
    return c["x"].astype(want.dtype) if int(c["kind"]) else c["x"]


GRID_CASES = _grid_cases()


@pytest.mark.parametrize("c", GRID_CASES, ids=lambda c: f"{int(c['kind'])}-{c['x'].dtype}")
def test_grid_is_bitwise_the_owner_and_folds_the_batch(c):
    x, want = _x(c), c["out"]
    try:
        t = torch.from_numpy(x)
    except TypeError:
        pytest.skip("dtype not a torch dtype here")
    prov: dict = {}
    out = dispatch.op("resample:grid", t, provenance=prov, **_kw(c))
    assert prov == {"backends": {"resample:grid": "cpu"}}
    assert out.numpy().tobytes() == np.ascontiguousarray(want).tobytes()
    batch = dispatch.op("resample:grid", torch.stack([t, t]), **_kw(c))
    assert batch.shape == (2, *want.shape)
    assert all(b.numpy().tobytes() == out.numpy().tobytes() for b in batch)


def test_grid_unknown_interpolation_and_bad_rank_raise():
    c = GRID_CASES[0]
    with pytest.raises(Exception, match="gaussian"):
        kw = {**_kw(c), "interpolation": "gaussian"}
        dispatch.op("resample:grid", torch.from_numpy(_x(c)), **kw)
    with pytest.raises(ValueError, match="wants"):
        dispatch.op("resample:grid", torch.zeros(4, 4), **_kw(c))


def _rand(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g, dtype=torch.float64) * 50).to(dtype)


SIZES = [(9, 9, 14, 23), (100, 100, 33, 47), (50, 50, 150, 200), (8, 21, 8, 130)]


@needs_fused
@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("h, w, ho, wo", SIZES)
def test_bilinear_batch_is_torchs(h, w, ho, wo, dtype, ac):
    x = _rand(2, 3, h, w, dtype=dtype, seed=h + ho)
    out = dispatch.op("resample:interpolate", x, size=(ho, wo), mode="bilinear", align_corners=ac)
    want = F.interpolate(x, size=(ho, wo), mode="bilinear", align_corners=ac)
    assert out.dtype == dtype and torch.equal(out.view(torch.uint8), want.view(torch.uint8))


@needs_fused
@pytest.mark.parametrize("ac", [False, True])
@pytest.mark.parametrize("h, w, ho, wo", SIZES)
def test_bicubic_batch_is_torchs(h, w, ho, wo, ac):
    x = _rand(2, 3, h, w, seed=w + wo)
    out = dispatch.op("resample:interpolate", x, size=(ho, wo), mode="bicubic", align_corners=ac)
    want = F.interpolate(x, size=(ho, wo), mode="bicubic", align_corners=ac)
    assert torch.equal(out, want)


@needs_fused
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.uint8])
@pytest.mark.parametrize("h, w, ho, wo", [*SIZES, (7, 7, 14, 14)])
def test_nearest_batch_is_torchs(h, w, ho, wo, dtype):
    x = _rand(2, 3, h, w, seed=h).to(dtype)
    out = dispatch.op("resample:interpolate", x, size=(ho, wo), mode="nearest")
    assert out.dtype == dtype
    # torch has no integer nearest kernel here; an int16/uint8 value is exact in float32.
    src = x if dtype.is_floating_point else x.float()
    ref = F.interpolate(src, size=(ho, wo), mode="nearest")
    assert torch.equal(out, ref.to(dtype))


def test_the_batch_fold_is_the_per_item_result():
    x = _rand(3, 2, 20, 30)
    for mode in ("bilinear", "bicubic", "nearest"):
        whole = dispatch.op("resample:interpolate", x, size=(11, 17), mode=mode)
        for i in range(3):
            one = dispatch.op("resample:interpolate", x[i : i + 1], size=(11, 17), mode=mode)
            assert torch.equal(whole[i : i + 1], one), mode


@needs_fused
def test_a_wrong_align_corners_fails_the_parity_check():
    x = _rand(1, 2, 9, 9)
    for mode in ("bilinear", "bicubic"):
        out = dispatch.op("resample:interpolate", x, size=(14, 23), mode=mode, align_corners=True)
        wrong = F.interpolate(x, size=(14, 23), mode=mode, align_corners=False)
        assert not torch.equal(out, wrong), mode


def test_unknown_mode_and_area_raise_by_name():
    x = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="unknown mode 'lanczos'"):
        dispatch.op("resample:interpolate", x, size=(8, 8), mode="lanczos")
    with pytest.raises(ValueError, match="align_corners"):
        dispatch.op("resample:interpolate", x, size=(2, 2), mode="area", align_corners=False)
    with pytest.raises(ValueError, match="align_corners"):
        dispatch.op("resample:interpolate", x, size=(8, 8), mode="nearest", align_corners=False)
    with pytest.raises(ValueError, match="positive"):
        dispatch.op("resample:interpolate", x, size=(0, 8))


def _gs_case(k, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 3, *(7, 9, 8)[3 - k :], generator=g)
    grid = torch.rand(2, *(4, 5, 3)[3 - k :], k, generator=g) * 2.6 - 1.3
    return x, grid


@needs_fused
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("pad", ["zeros", "border"])
@pytest.mark.parametrize("ac", [False, True])
def test_grid_sample_2d_and_3d_match_torch(k, pad, ac):
    x, grid = _gs_case(k)
    out = dispatch.op("resample:grid_sample", x, grid, padding_mode=pad, align_corners=ac)
    want = F.grid_sample(x, grid, "bilinear", pad, ac)
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-6)


def _gs_golden():
    with np.load(GOLD / "grid_sample_golden.npz") as z:
        # The NaN-grid ("nf") cases already fail in tests/test_grid_sample.py on this CPU.
        return sorted(k.split("__", 1)[1] for k in z.files if k.startswith("out__")
                      and not k.split("__")[1].startswith("nf"))


@pytest.mark.parametrize("case", _gs_golden())
def test_grid_sample_goldens_are_bitwise_through_dispatch(case):
    key, pad, ac = case.split("__")
    with np.load(GOLD / "grid_sample_golden.npz") as z:
        grid = z[f"gridnan__{key}"] if pad == "zeros" else z[f"grid__{key}"]
        x, want = z[f"x__{key}"], z[f"out__{case}"]
    out = dispatch.op(
        "resample:grid_sample",
        torch.from_numpy(x),
        torch.from_numpy(grid),
        padding_mode=pad,
        align_corners=bool(int(ac)),
    )
    assert out.numpy().tobytes() == want.tobytes()


@needs_fused
def test_a_wrong_align_corners_fails_the_grid_sample_check():
    x, grid = _gs_case(2)
    out = dispatch.op("resample:grid_sample", x, grid, align_corners=True)
    assert not torch.allclose(out, F.grid_sample(x, grid, "bilinear", "zeros", False))


def test_grid_sample_unknown_padding_raises():
    x, grid = _gs_case(2)
    with pytest.raises(ValueError, match="padding_mode"):
        dispatch.op("resample:grid_sample", x, grid, padding_mode="reflection")


def test_a_cuda_tensor_raises_by_name_and_never_falls_back(monkeypatch):
    # No GPU needed: the resolver is told the tensors are CUDA, as device_of would on a node.
    monkeypatch.setattr(dispatch, "device_of", lambda *t, **k: torch.device("cuda", 0))
    reasons = {
        "resample:interpolate": "after S4-E",
        "resample:grid_sample": "after S4-E",
    }
    for name, why in reasons.items():
        with pytest.raises(NotImplementedError, match=rf"{name} has no cuda path.*{why}"):
            dispatch.op(name, torch.zeros(1, 1, 4, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_real_cuda_tensor_raises():
    with pytest.raises(NotImplementedError, match="resample:interpolate has no cuda path"):
        dispatch.op("resample:interpolate", torch.zeros(1, 1, 4, 4, device="cuda"), size=(8, 8))


def test_an_input_requiring_grad_raises():
    x = torch.zeros(1, 1, 4, 4, requires_grad=True)
    with pytest.raises(ValueError, match="requires grad"):
        dispatch.op("resample:interpolate", x, size=(8, 8))


def test_the_rows_are_listed_with_reasons_and_the_ratchet_holds():
    ops = {"resample:interpolate", "resample:grid_sample"}
    assert ops <= set(coverage.TENSOR_OPS) and ops == set(coverage.MISSING_CUDA)
    assert all(coverage.MISSING_CUDA[o] for o in ops)
    assert "cuda" in coverage.TENSOR_OPS["resample:grid"] and coverage.CEILING == 2
    assert coverage.violations() == []
