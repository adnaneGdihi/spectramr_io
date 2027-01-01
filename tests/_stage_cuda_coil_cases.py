"""Shared fixtures of the CUDA coil-stage tests (lane L9e): builders and the bitwise comparison."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
gpu_stage = None
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
IDS = [f"s{k}" for k in range(B)]


def _c(shape, seed, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    x = torch.complex(torch.randn(shape, generator=g, dtype=torch.float64),
                      torch.randn(shape, generator=g, dtype=torch.float64))  # fmt: skip
    return x.to(dtype)


def _data(v):
    """An image dict's data (the device returns a created image as one), else `v`."""
    return v["data"] if isinstance(v, dict) and "data" in v else v


def _bits(t):
    t = t.contiguous()
    if t.is_complex():
        t = torch.view_as_real(t).contiguous()
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _kspace(c, dtype, seed, gap):
    x = _c((B, c, 9, 8, 1), seed, dtype)
    x[:, :, :, ::gap] = 0
    x[0, 0, 0, 1] = complex(float("nan"), 0.0)  # NaN sums are not > 0
    x[1, 1, 2, 1] = complex(float("inf"), 1.0)
    x[1, 0, 3, 3] = complex(float("-inf"), 0.0)
    x[2, :, 4, 1] = 0
    x[2, 0, 4, 1] = complex(1e-45 if dtype == torch.complex64 else 5e-324, 0.0)  # subnormal
    x[2, :, 5, 1] = 0
    x[2, 1, 5, 1] = complex(-0.0, -0.0)
    return x


def _shell(name, options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _svd_case(entries, k, lines=None, solver="svd"):
    """The SVD stage on both sides from one option dict: gan_mri's class may add its own text to
    the stamp, which is not the stage's."""
    name = "SVDCoilCompressionOnInput"
    opts = {"num_virtual_coils": k, "calibration_lines": lines, "basis_solver": solver,
            "non_coil": []}  # fmt: skip
    return _host_and_device(name, _shell(name, opts), entries, (), opts)


def _host_and_device(name, stage, entries, arrays=(), opts=None, host=None):
    """The host stage per item, collated, and the device stage on the batch (`host`: per-item
    non-tensor entries, one list per key)."""
    T = pytest.importorskip("spectramr.data.plane")
    out = []
    for k in range(B):
        fields = {key: v[k].clone() if key in arrays else T.ScalarImage(tensor=v[k].clone())
                  for key, v in entries.items()}  # fmt: skip
        with T.draw_scope(IDS[k], pass_index=0, seed=13):
            extra = {key: v[k] for key, v in (host or {}).items()}
            out.append(stage(T.Subject(**fields, **extra, file_id=IDS[k])))
    want = nat.plane_collate(out)
    batch = {k: v.cuda() for k, v in entries.items()} | {"file_id": list(IDS)} | (host or {})
    opts = stage._plane_options() if opts is None else opts
    dev = dict(gpu_stage.stage(name, batch, opts).check())
    return want, dev


def _assert_bitwise(want, dev):
    assert set(dev) == set(want), (sorted(dev), sorted(want))
    for key, w in want.items():
        d = _data(dev[key])
        if isinstance(w, dict) and "data" in w:
            w = w["data"]
        if torch.is_tensor(w):
            d = d.cpu()
            assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
            assert torch.equal(_bits(d), _bits(w)), (key, (_bits(d) != _bits(w)).sum())
        else:
            assert type(d) is type(w) and d == w, (key, d, w)


def _spd(c, seed, dtype):
    a = _c((B, c, c), seed, torch.complex128)
    cov = a @ a.mH / c + 0.5 * torch.eye(c, dtype=torch.complex128)
    return cov.to(dtype) if dtype.is_complex else cov.real.to(dtype)


def _poison(x):
    x.view(-1)[3] = complex(float("inf"), 1.0) if x.is_complex() else float("inf")
    x.view(-1)[17] = complex(float("nan"), 0.0) if x.is_complex() else float("nan")
    x.view(-1)[18] = complex(1e-45, -3e-39) if x.is_complex() else 1e-45
    return x


def _assert_close(want, dev, rel=2e-6):
    """cuFFT against the host FFT: equal shapes, dtypes and NaN positions; within `rel` of the
    output's peak (the lanes/REPIN.md L9e CoilCombine row)."""
    assert set(dev) == set(want), (sorted(dev), sorted(want))
    for key, w in want.items():
        if isinstance(w, dict) and "data" in w:
            w = w["data"]
        if not torch.is_tensor(w):
            continue
        d = _data(dev[key]).cpu()
        assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
        assert torch.equal(d.isnan(), w.isnan()), key
        ok = ~w.isnan()
        peak = w[ok].abs().max().item() if ok.any() else 0.0
        err = (d[ok].double() - w[ok].double()).abs().max().item() if ok.any() else 0.0
        assert err <= rel * peak, (key, err, peak)
