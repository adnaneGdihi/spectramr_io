"""The CUDA `KSpaceNormalizationTransform`: in the `kspace` domain the scale (a radix-selected
torch quantile of the host's magnitudes) and every output are bitwise the host's, the float32
log rescale apart (log1p rounded from float64: ulp); the image domains go through cuFFT, so the
scale and the outputs agree with the host to rounding."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_bitwise, assert_close, seed_specials  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
NAME = "KSpaceNormalizationTransform"


def _shell(options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = NAME

        def _plane_options(self):
            return dict(options)

    return Shell()


def _opts(domain="kspace", log=False, cf=None, ref="target", patch="owner_magnitude_shape",
          pe=None):  # fmt: skip
    return {"percentile": 0.99, "eps": 1e-6, "log_scaling": log, "center_fraction": cf,
            "scale_domain": domain, "phase_encode_axis": pe, "scale_reference": ref,
            "patch_dims": patch}  # fmt: skip


def _x(shape, dtype, seed=0, specials=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64) * 7.0
    if specials:
        seed_specials(x)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -2))
    return x.to(dtype)


def _run(entries, opts):
    subjects = [T.Subject(**{k: T.ScalarImage(tensor=v[i].clone()) for k, v in entries.items()},
                          file_id=f"f{i}") for i in range(B)]  # fmt: skip
    stage = _shell(opts)
    want = nat.plane_collate([stage(s) for s in subjects])
    got = dict(gpu_stage.stage(NAME, {k: v.cuda() for k, v in entries.items()}, opts,
                               image=next(iter(entries))))  # fmt: skip
    return got, want


def _data(v):
    return v["data"] if isinstance(v, dict) else v


def _check(entries, opts, tol=None):
    got, want = _run(entries, opts)
    for key in [*entries, "kspace_scale"]:
        w, d = _data(want[key]), got[key].cpu()
        assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
        if tol is None:
            assert_bitwise(d, w, key)
        else:
            assert_close(d, w, tol, key)
    for key in ("kspace_log_scaled", "kspace_normalized"):
        assert list(got[key]) == list(want[key]), key


DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]


@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(4, 16, 12, 1), (2, 2, 10, 3), (3, 9, 7, 2)])
def test_kspace_domain_is_bitwise(dtype, shape) -> None:
    _check({"kspace": _x(shape, dtype), "target": _x(shape, dtype, seed=1)}, _opts())


@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("patch", ["owner_magnitude_shape", "spatial"])
def test_kspace_domain_log_patch(dtype, patch) -> None:
    tol = 2e-7 if dtype in (torch.float32, torch.complex64) else 1e-15
    _check({"kspace": _x((4, 16, 12, 2), dtype)}, _opts(log=True, cf=0.25, patch=patch), tol)


@GPU
def test_kspace_source_takes_its_own_scale() -> None:
    e = {"input": _x((2, 8, 6, 1), torch.complex64), "kspace_source": _x((2, 8, 6, 1),
         torch.complex64, seed=2) * 3}  # fmt: skip
    _check(e, _opts(ref="input"))


@GPU
def test_specials_follow_the_host() -> None:
    _check({"kspace": _x((4, 16, 12, 1), torch.float32, specials=True)}, _opts())


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
@pytest.mark.parametrize("domain,pe", [("image", None), ("acs", -2), ("acs", -1),
                                       ("acs_window", None)])  # fmt: skip
def test_image_domains_match_to_rounding(dtype, domain, pe) -> None:
    opts = _opts(domain=domain, cf=0.25, pe=pe)
    _check({"kspace": _x((4, 16, 12, 2), dtype)}, opts, 2e-6)


@GPU
def test_many_coils_take_the_grouped_sum() -> None:
    _check({"kspace": _x((20, 8, 6, 1), torch.complex64)}, _opts(domain="image"), 2e-6)


@GPU
def test_refusals_are_the_hosts() -> None:
    x = {"kspace": _x((3, 8, 6, 1), torch.float32)}
    with pytest.raises(ValueError, match="Re/Im interleaved"):
        gpu_stage.stage(NAME, {k: v.cuda() for k, v in x.items()}, _opts(domain="image"),
                        image="kspace")  # fmt: skip
    with pytest.raises(KeyError, match="kspace_scale_reference"):
        gpu_stage.stage(NAME, {k: v.cuda() for k, v in x.items()}, _opts(ref="input"),
                        image="kspace")  # fmt: skip
