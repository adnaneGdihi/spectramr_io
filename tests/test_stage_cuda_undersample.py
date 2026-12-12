"""The CUDA `RetrospectiveImageUndersampling`: the same fixed per-shape mask as the host, applied
between two cuFFT transforms, so the magnitude agrees with the host's FFT to rounding (relative
to the image's peak), specials held to the library-FFT contract."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_close, seed_specials  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
NAME = "RetrospectiveImageUndersampling"
KINDS = ["uniform_cartesian", "cartesian_lines", "equispaced", "gaussian", "variable_density",
         "random", "cartesian_peripheral", "radial", "spiral", "sle_kappa"]  # fmt: skip
TOL = {torch.float32: 2e-6, torch.float64: 1e-14}


def _shell(options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = NAME

        def _plane_options(self):
            return dict(options)

    return Shell()


def _x(shape, dtype, specials=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64).abs()
    if specials:
        seed_specials(x)
    return x.to(dtype)


def _opts(kind="equispaced", r=4.0, key="input"):
    return {"acceleration": r, "center_fraction": 0.08, "mask_type": kind, "image_key": key}


def _check(x, opts, key="input", tol=None):
    subjects = [T.Subject(**{key: T.ScalarImage(tensor=x[k].clone())}, file_id=f"f{k}")
                for k in range(B)]  # fmt: skip
    stage = _shell(opts)
    want = nat.plane_collate([stage(s) for s in subjects])[key]["data"]
    got = dict(gpu_stage.stage(NAME, {key: x.cuda()}, opts, image=key))[key]
    assert (tuple(got.shape), got.dtype) == (tuple(want.shape), want.dtype)
    assert_close(got.cpu(), want, tol or TOL[x.dtype], f"{opts['mask_type']}", fft_specials=True)


@GPU
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_every_mask_type_matches_the_host(kind, dtype) -> None:
    _check(_x((2, 32, 24, 3), dtype), _opts(kind))


@GPU
@pytest.mark.parametrize("shape", [(1, 15, 9, 1), (3, 16, 13, 2), (2, 1, 8, 1)])
def test_odd_and_thin_planes(shape) -> None:
    _check(_x(shape, torch.float32), _opts("uniform_cartesian", 2.0))


@GPU
def test_non_finite_input_follows_the_fft_contract() -> None:
    _check(_x((2, 16, 12, 2), torch.float32, specials=True), _opts())


@GPU
def test_acceleration_one_returns_the_image() -> None:
    x = _x((1, 8, 6, 1), torch.float32)
    got = dict(gpu_stage.stage(NAME, {"input": x.cuda()}, _opts(r=1.0), image="input"))["input"]
    assert torch.equal(got.cpu(), x)


@GPU
def test_other_key_and_bad_dtype_raise_as_the_host() -> None:
    _check(_x((1, 12, 10, 1), torch.float32), _opts(key="target"), key="target")
    with pytest.raises(TypeError, match="float32 or float64 magnitude image"):
        gpu_stage.stage(NAME, {"input": torch.zeros((B, 1, 4, 4, 1), dtype=torch.complex64,
                                                     device="cuda")}, _opts(), image="input")
    with pytest.raises(KeyError, match="subject has no 'target' key"):
        gpu_stage.stage(NAME, {"input": _x((1, 4, 4, 1), torch.float32).cuda()},
                        _opts(key="target"), image="input")


@GPU
@pytest.mark.parametrize("r", [4.0, 8.0])
def test_sle_keeps_dc(r) -> None:
    """A constant image keeps its mean only when the mask samples DC (sle_kappa did not)."""
    x = torch.ones((B, 1, 32, 24, 1), dtype=torch.float32)
    opts = _opts("sle_kappa", r)
    got = dict(gpu_stage.stage(NAME, {"input": x.cuda()}, opts, image="input"))["input"]
    assert float(got.mean()) > 0.99
    _check(x, opts)
