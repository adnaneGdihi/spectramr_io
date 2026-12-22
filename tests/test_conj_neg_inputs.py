"""torch's lazy conj/neg flags: an entry that reads a tensor by pointer must see the values, not
the raw bytes. Every case is ``op(lazy) == op(resolved)`` bitwise; a written buffer refuses a flag.

The CPU cases need no GPU; the CUDA ones need a ``--features cuda`` wheel.
"""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from spectramr_io import (
    area_entries,
    coil_ops,
    coil_reduce_ops,
    csm,
    dispatch,
    filter_entries,
    gpu,
    hermitian,
    quantiles,
    reorient,
    resample_ops,
    selection,
    toeplitz_entries,
    window,
)

CUDA = torch.cuda.is_available() and gpu.available()
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA")),
]
ONLY_CUDA = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")


def lazy(t):
    """``t``'s values with the conj (complex) or neg (real) bit set over the opposite raw bytes."""
    if not (t.is_floating_point() or t.is_complex()):
        return t
    out = t.conj().resolve_conj().conj() if t.is_complex() else torch._neg_view(t.neg())
    assert out.is_conj() or out.is_neg()
    return out


def rand(shape, dtype=torch.complex64, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    return torch.randn(shape, dtype=dtype, generator=g)


def real(shape, seed=0):
    return rand(shape, torch.float32, seed)


def bytes_of(v):
    if hasattr(v, "__array_interface__") and not isinstance(v, torch.Tensor):
        v = torch.from_numpy(v)
    if isinstance(v, torch.Tensor):
        v = v.resolve_conj().resolve_neg().contiguous().cpu()
        return (tuple(v.shape), str(v.dtype), v.reshape(-1).view(torch.uint8).numpy().tobytes())
    if isinstance(v, dict):
        return {k: bytes_of(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [bytes_of(x) for x in v]
    return v


def check(fn, *inputs):
    want = bytes_of(fn(*inputs))
    assert bytes_of(fn(*[lazy(t) for t in inputs])) == want


def _window(x, pred, w):
    acc = torch.zeros((1, 2, 12, 12), device=x.device)
    window.accumulate(acc, pred, w, (8, 8), 0.5, 0)
    return window.finish(acc, w, (8, 8), 0.5)


def _hermitian(n=6):
    a = rand((3, n, n))
    return a + a.mH.resolve_conj()


def _reorient(x):
    affine = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    return reorient.canonical_tensor(x, affine)[0]


#: name -> (inputs, call); each call runs on the device of its inputs.
CASES = {
    "coils:mix": (lambda: (rand((3, 4)), rand((2, 4, 5, 6))), coil_ops.coil_mix),
    "coils:unit_rss": (lambda: (rand((4, 5, 6)),), coil_ops.unit_coil_rss),
    "coils:rss": (lambda: (rand((4, 5, 6)),), coil_reduce_ops.rss),
    "coils:magnitude": (lambda: (rand((4, 5)),), coil_reduce_ops.magnitude),
    "coils:sense_combine": (
        lambda: (rand((4, 5, 6)), rand((4, 5, 6), seed=1)),
        lambda x, s: coil_ops.sense_combine(x, s, coil_axis=0),
    ),
    "coils:mask_covariance": (
        lambda: (rand((4, 4)), torch.tensor([True, False, True, True])),
        coil_reduce_ops.mask_covariance,
    ),
    "linalg:eigh": (lambda: (_hermitian(),), hermitian.eigh),
    "coils:power_iter": (
        lambda: (rand((1, 4, 24, 24)),),
        lambda k: csm.power_iter_maps(k, 4, num_iter=4).maps,
    ),
    "nufft:toeplitz": (
        lambda: (real((2, 50)).clamp(-3, 3), real((50,)).abs(), rand((2, 8, 8))),
        lambda t, w, x: toeplitz_entries.toeplitz_apply(
            toeplitz_entries.toeplitz_kernel(t, (8, 8), w), x
        ),
    ),
    "resample:area": (
        lambda: (real((2, 3, 9, 11)),),
        lambda x: (
            area_entries.area_cpu(x, size=(4, 5))
            if not x.is_cuda
            else resample_ops.resample_area(x, size=(4, 5))
        ),
    ),
    "resample:interpolate": (
        lambda: (real((2, 3, 9, 11)),),
        lambda x: (
            resample_ops.resample_interpolate(x, size=(4, 5))
            if not x.is_cuda
            else dispatch.op("resample:interpolate", x, size=(4, 5))
        ),
    ),
    "window": (
        lambda: (real((1, 2, 12, 12)), real((4, 2, 8, 8), 1), real((8, 8)).abs()),
        _window,
    ),
    "window:extract": (
        lambda: (rand((1, 2, 12, 12)),),
        lambda x: window.extract(x, (8, 8), 0.5),
    ),
    "reorient": (lambda: (rand((2, 3, 4, 5)),), _reorient),
    "select:topk_half": (
        lambda: (real((3, 17)).half(),),
        lambda x: selection.topk(x, 4),
    ),
    "select:kthvalue": (lambda: (real((3, 17)),), lambda x: selection.kthvalue(x, 4)),
    "select:argsort": (lambda: (real((3, 17)),), selection.argsort),
    "select:percentile": (
        lambda: (real((41,)),),
        lambda x: quantiles.percentile(x, (2.0, 98.0)),
    ),
    "transform:flip": (
        lambda: (rand((3, 4, 5)),),
        lambda x: dispatch.op("transform:flip", x, axes=(1,)),
    ),
    "transform:shift_kspace": (
        lambda: (rand((2, 8, 8)),),
        lambda x: dispatch.op("transform:shift_kspace", x, dy=0.25, dx=1.5),
    ),
    "transform:unary": (
        lambda: (real((3, 5)),),
        lambda x: (
            filter_entries.unary_cpu(x, op="exp")
            if not x.is_cuda
            else dispatch.op("transform:unary", x, op="exp")
        ),
    ),
    "norm:zscore": (lambda: (real((3, 16)),), lambda x: dispatch.op("norm:zscore", x)[0]),
    "norm:kspace_normalize": (
        lambda: (rand((3, 16)),),
        lambda x: dispatch.op("norm:kspace_normalize", x)[0],
    ),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_lazy_input_reads_as_its_values(name, device):
    make, fn = CASES[name]
    check(fn, *[t.to(device) for t in make()])


def test_resolved_is_the_tensor_itself_without_a_flag():
    x = rand((3, 4))
    assert dispatch.resolved(x) is x
    got = dispatch.resolved(lazy(x))
    assert not got.is_conj() and torch.equal(got, x)
    y = dispatch.resolved(lazy(real((5,))))
    assert not y.is_neg() and torch.equal(y, real((5,)))


@pytest.mark.parametrize("device", DEVICES)
def test_a_flagged_output_buffer_is_refused(device):
    acc = lazy(torch.zeros((1, 2, 12, 12), device=device))
    pred, w = real((4, 2, 8, 8)).to(device), real((8, 8)).abs().to(device)
    for call in (
        lambda: window.accumulate(acc, pred, w, (8, 8), 0.5, 0),
        lambda: window.finish(acc, w, (8, 8), 0.5),
        lambda: dispatch.require_dense_out(lazy(rand((3,))), "op"),
    ):
        with pytest.raises(ValueError, match="lazy conj/neg"):
            call()


def test_the_native_collate_reads_and_refuses_flags():
    from spectramr_io import _native

    items = [rand((3, 4), seed=i) for i in range(3)]
    reals = [real((3, 4), i) for i in range(3)]
    for ts in (items, reals):
        want = torch.stack(ts)
        out = torch.empty_like(want)
        _native.collate_stack_into([lazy(t) for t in ts], out)
        assert torch.equal(out, want)
        with pytest.raises(ValueError, match="lazy conj/neg"):
            _native.collate_stack_into(ts, lazy(torch.empty_like(want)))


# -- the device-only entries ---------------------------------------------------------------------


@ONLY_CUDA
def test_degrade_transform_and_stage():
    from spectramr_io import gpu_stage
    from spectramr_io.gpu_chain import degrade_chain

    x = rand((2, 3, 24, 20)).cuda()
    check(lambda t: gpu.degrade("physics_registry", "gibbs", t, 0.5, 7), x)
    check(lambda t: degrade_chain([("recon_apodization", 0.8)], t, 7), x)
    v = real((2, 1, 8, 9, 7)).cuda()
    ghost = {"num_ghosts": 4, "axis": 0, "intensity": 0.5, "restore": 0.02}
    check(lambda t: gpu.transform("Ghosting", t, ghost), v)
    k = rand((2, 2, 8, 8, 2)).cuda()

    def stage(t):
        res = gpu_stage.stage(
            "AcquiredMeasurement",
            {"kspace": t, "file_id": ["a", "b"]},
            {"phase_encode_axis": -1},
        ).check()
        return {
            key: val
            for key, val in res.items()
            if isinstance(val, torch.Tensor) and key != "kspace"
        }

    check(stage, k)
    with pytest.raises(ValueError, match="lazy conj/neg"):
        gpu.degrade("physics_registry", "gibbs", x, 0.5, 7, out=lazy(torch.empty_like(x)))
    with pytest.raises(ValueError, match="lazy conj/neg"):
        gpu.transform("Ghosting", v, ghost, out=lazy(torch.empty_like(v)))


VOLUME_AXES = ("inflow_enhancement", "complex_gaussian", "rician", "emi", "resolution_snr", "spike")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", VOLUME_AXES)
def test_degrade_volume(axis, device):
    from spectramr_io.gpu_volume import degrade_volume

    geom = {"mode": "volume_3d", "voxel_mm": [3.0, 1.0, 1.0]}
    if axis == "inflow_enhancement":
        geom = {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.0], "slice_thickness_mm": 2.2}
    x = rand((2, 2, 7, 24, 20)).to(device)
    check(lambda t: degrade_volume(axis, t, 0.7, 7, geom), x)
    with pytest.raises(ValueError, match="lazy conj/neg"):
        degrade_volume(axis, x, 0.7, 7, geom, out=lazy(torch.empty_like(x)))


@ONLY_CUDA
def test_degrade_twin():
    pytest.importorskip("spectramr")
    from spectramr_io.gpu_twin import degrade_twin
    from test_degrade_twin import MASTER, make_x
    from test_degrade_twin_cuda_side import SIDE_CHAIN, _plan

    stages, levels = _plan(SIDE_CHAIN)
    x = make_x().cuda()
    check(lambda t: degrade_twin(t, stages, levels, MASTER), x)
    with pytest.raises(ValueError, match="lazy conj/neg"):
        degrade_twin(x, stages, levels, MASTER, out=lazy(torch.empty_like(x)))


@ONLY_CUDA
def test_noise_fit_nex_csm_and_nex_files():
    from spectramr_io import nex_files, noise_fit
    from spectramr_io.csm_espirit import espirit_maps

    k = rand((4, 4, 32, 32)).cuda()
    check(lambda t: noise_fit.fit_covariance(t, torch.ones(32, dtype=torch.bool)).covariance, k)
    check(lambda a, b: dispatch.op("nex_average", a, b, registration="none")[1], k, k * 0.5)
    check(lambda t: espirit_maps(t, acs_size=(12, 12), kernel_size=4), k)
    check(nex_files.host, k)


@ONLY_CUDA
def test_masks_device_grids():
    from spectramr_io import masks

    support = torch.ones((24, 24), device="cuda")
    calib = torch.zeros((24, 24), device="cuda")
    calib[10:14, 10:14] = 1.0
    check(lambda s, c: masks.poisson_batch(s, c, 100, 2.0, 2, 7)[0], support, calib)
