"""The CUDA `KSpaceTruncation`: the k-space cut is bitwise the host's; the Fourier resampling
runs through cuFFT and agrees with the host's FFT to rounding (relative to the image's norm)."""

from __future__ import annotations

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
if gpu.available():
    from spectramr_io import gpu_stage
B = 3


def _shell(options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "KSpaceTruncation"

        def _plane_options(self):
            return dict(options)

    return Shell()


def _x(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64)
    seed_specials(x)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -2))
    return x.to(dtype)


def _subjects(entries, arrays=()):
    out = []
    for k in range(B):
        f = {n: (v[k].clone() if n in arrays else T.ScalarImage(tensor=v[k].clone()))
             for n, v in entries.items()}  # fmt: skip
        out.append(T.Subject(**f, file_id=f"f{k}"))
    return out


def _host(entries, opts, arrays=()):
    stage = _shell(opts)
    return nat.plane_collate([stage(s) for s in _subjects(entries, arrays)])


def _data(v):
    return v["data"] if isinstance(v, dict) else v


def _check(entries, opts, arrays=(), tol=None):
    want = _host(entries, opts, arrays)
    # The device batch is the host-collated input (a bool image lifts as uint8, for one).
    given = nat.plane_collate(_subjects(entries, arrays))
    batch = {k: _data(given[k]).cuda() for k in entries}
    got = dict(gpu_stage.stage("KSpaceTruncation", batch, opts, image=next(iter(entries))))
    for key, w in want.items():
        if key == "file_id":
            continue
        w, d = _data(w), got[key]
        assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
        d = d.cpu()
        if not (d.is_floating_point() or d.is_complex()):
            assert torch.equal(d, w), key
        elif tol is None or key in ("native_matrix", "voxel_spacing_mm"):
            assert_bitwise(d, w, key)
        else:
            assert_close(d, w, tol, key, fft_specials=True)
    return got


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.int16, torch.uint8,
                                   torch.complex128, torch.bool])  # fmt: skip
@pytest.mark.parametrize("size", [(8, 6), (16, 12), (5, 3), (1, 1)])
def test_kspace_cut_is_bitwise(dtype, size) -> None:
    x = _x((2, 16, 12, 3), torch.float32) > 0 if dtype == torch.bool else _x((2, 16, 12, 3), dtype)
    _check({"kspace": x}, {"size": list(size), "kspace_dataset": True})


@GPU
@pytest.mark.parametrize(
    "dtype,tol",
    [(torch.float32, 3e-6), (torch.complex64, 3e-6), (torch.float64, 1e-14),
     (torch.complex128, 1e-14)],
)  # fmt: skip
@pytest.mark.parametrize("grid,size", [((16, 12), (8, 6)), ((15, 11), (7, 4)), ((9, 10), (9, 3)),
                                       ((32, 30), (31, 1))])  # fmt: skip
def test_resampling_agrees_with_the_host_fft(dtype, tol, grid, size) -> None:
    entries = {"image": _x((2, *grid, 2), dtype), "kspace": _x((2, *grid, 2), torch.complex64, 1)}
    _check(entries, {"size": list(size), "kspace_dataset": True}, tol=tol)


@GPU
@pytest.mark.parametrize("spacing", [(B,), (B, 1), (B, 2)])
@pytest.mark.parametrize("sdtype", [torch.float32, torch.float64, torch.int64, torch.int32])
def test_native_matrix_and_spacing_are_the_hosts(spacing, sdtype) -> None:
    s = (torch.arange(1, 1 + torch.Size(spacing).numel()).reshape(spacing) * 0.7).to(sdtype)
    entries = {"kspace": _x((1, 12, 10, 1), torch.complex64), "voxel_spacing_mm": s}
    _check(entries, {"size": [7, 4], "kspace_dataset": True}, arrays=("voxel_spacing_mm",))


@GPU
def test_errors_are_the_hosts() -> None:
    x = _x((1, 8, 8, 1), torch.float32).cuda()
    with pytest.raises(ValueError, match=r"\[9, 4\] exceeds the in-plane size \[8, 8\]"):
        gpu_stage.stage("KSpaceTruncation", {"input": x}, {"size": [9, 4], "kspace_dataset": True})
    with pytest.raises(TypeError, match="not int16 \\('image'\\)"):
        gpu_stage.stage("KSpaceTruncation", {"image": x.to(torch.int16)},
                        {"size": [4, 4], "kspace_dataset": True}, image="image")  # fmt: skip


def _collated(entries, kinds):
    subs = []
    for k in range(B):
        f = {}
        for n, v in entries.items():
            cls = T.LabelMap if kinds.get(n) == "label" else T.ScalarImage
            aff = torch.eye(4, dtype=torch.float64)
            aff[:3, :3] *= torch.tensor([0.7, 1.3, 2.0], dtype=torch.float64)
            aff[:3, 3] = torch.tensor([k, -2.5, 1.0 / 3.0], dtype=torch.float64)
            f[n] = cls(tensor=v[k].clone(), affine=aff.numpy())
        subs.append(T.Subject(**f, file_id=f"f{k}"))
    return subs


@GPU
def test_affines_are_scaled_bitwise_and_label_maps_raise() -> None:
    import numpy as np

    opts = {"size": [7, 5], "kspace_dataset": True}
    entries = {"kspace": _x((2, 15, 11, 1), torch.complex64), "image": _x((1, 15, 11, 1),
               torch.float32, 2)}  # fmt: skip
    subs = _collated(entries, {})
    want = nat.plane_collate([_shell(opts)(s) for s in subs])
    given = nat.plane_collate(subs)
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    got = gpu_stage.stage("KSpaceTruncation", batch, opts, image="kspace")
    for key in entries:
        a = got[key]["affine"]
        a = a.cpu().numpy() if torch.is_tensor(a) else a
        assert np.array_equal(a.view(np.int64), np.asarray(want[key]["affine"]).view(np.int64))
    seg = _collated({"seg": _x((1, 15, 11, 1), torch.float32)}, {"seg": "label"})
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in nat.plane_collate(seg).items()}  # fmt: skip
    with pytest.raises(ValueError, match="'seg' is a label map in the image domain"):
        gpu_stage.stage("KSpaceTruncation", batch, opts, image="seg")


@GPU
def test_the_spectrum_pack_stays_inside_its_workspace(monkeypatch) -> None:
    """d > 1 with P*D*H*W short of a whole block: the pack's tail threads must not write past the
    spectrum. A 1x1 window leaves almost nothing after it, so an overrun reaches guard bytes."""
    guard, made, real_empty = 4096, [], torch.empty

    def empty(*size, dtype=None, device=None, **kw):
        if dtype is torch.uint8 and device is not None and torch.device(device).type == "cuda":
            n = int(size[0])
            big = torch.full((n + guard,), 0xA5, dtype=torch.uint8, device=device)
            made.append((big, n))
            return big[:n]
        return real_empty(*size, dtype=dtype, device=device, **kw)

    x = _x((2, 8, 6, 3), torch.float32).cuda()  # 3 x 2 x 3 = 18 planes of 48: 864 threads
    monkeypatch.setattr(torch, "empty", empty)
    gpu_stage.stage("KSpaceTruncation", {"image": x}, {"size": [1, 1], "kspace_dataset": True},
                    image="image")  # fmt: skip
    monkeypatch.setattr(torch, "empty", real_empty)
    torch.cuda.synchronize()
    assert made, "the stage allocated no workspace"
    for big, n in made:
        assert bool((big[n:] == 0xA5).all()), "a kernel wrote past the workspace"
