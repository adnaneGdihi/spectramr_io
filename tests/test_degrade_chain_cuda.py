"""The compound degradation chain on a device batch (``spectramr_io.gpu_chain``).

A chain is bitwise the sequential single-link ``gpu.degrade`` calls on the complex batch with the
same seeds, then ``|y|`` once; against the host chain it holds the FFT tolerance of
``test_degrade_cuda.py``. These tests run on a GPU node (P100, V100, Ada) and skip elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from _device_parity import assert_bitwise, assert_close
from spectramr_io import gpu

torch = pytest.importorskip("torch")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
REG, SEED = "physics_registry", 20261215
VOXEL_AXES = {"gradient_delay", "respiratory_motion"}
MULTICOIL = {"correlated_coil_noise"}


def _req(links):
    return ("multicoil",) if any(a in MULTICOIL for a, _ in links) else ()


# No link is in both the simulator's native bank and the registry, which a host chain refuses.
# (links, relative tolerance against the host chain: the FFT's rounding, compounded per link)
CHAINS = [
    ([("recon_apodization", 0.8)], 2e-5),
    ([("t2star_blur", 0.5), ("correlated_coil_noise", 0.7)], 1e-4),
    ([("recon_apodization", 0.8), ("slice_pve", 0.9), ("complex_gaussian", 0.4)], 1e-4),
    ([("complex_gaussian", 0.4), ("gradient_delay", 0.6), ("t2star_blur", 0.25)], 1e-4),
]
SHAPES = [(2, 4, 64, 48), (1, 3, 33, 47)]


def _x(shape, dtype):
    rng = np.random.default_rng(sum(shape))
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return x.astype(np.complex64) if dtype == "complex64" else np.abs(x).astype(np.float32)


def _magnitude(z: np.ndarray) -> np.ndarray:
    """``|z|`` correctly rounded, as the device's ``hypot_cr`` and the host's ``exact::hypotf``."""
    re, im = z.real.astype(np.float64), z.imag.astype(np.float64)
    return np.sqrt(re * re + im * im).astype(np.float32)


def _ids(v) -> str:
    return "+".join(a for a, _ in v) if isinstance(v, list) else str(v)


def _sequential(links, x: torch.Tensor) -> torch.Tensor:
    """The links as single ``gpu.degrade`` calls on the complex batch."""
    z = x.to(torch.complex64)
    for axis, theta in links:
        ins = {"voxel_mm": None} if axis in VOXEL_AXES else None
        z = gpu.degrade(REG, axis, z, theta, SEED, inputs=ins)
    return z


def _host(links, x: np.ndarray) -> np.ndarray:
    """The host chain's ``|y|``: ``DegradationChainCore`` when this wheel has it, else its
    documented definition (the links as ``degrade_into`` calls on the complex batch)."""
    core = getattr(nat, "DegradationChainCore", None)
    if core is not None:
        out = np.empty(x.shape, np.float32)
        need = ["multicoil"] if any(a in MULTICOIL for a, _ in links) else None
        core(links, need).apply_into(x, out, SEED)
        return out
    z = x.astype(np.complex64)
    for axis, theta in links:
        nxt = np.empty_like(z)
        ins = {"voxel_mm": None} if axis in VOXEL_AXES else None
        nat.degrade_into(REG, axis, z, nxt, theta, SEED, inputs=ins)
        z = nxt
    return _magnitude(z)


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize(("links", "rtol"), CHAINS, ids=lambda v: _ids(v))
def test_chain_is_the_sequential_single_link_calls_bitwise(links, rtol, shape, dtype) -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = torch.from_numpy(_x(shape, dtype)).cuda()
    got = degrade_chain(links, x, SEED, requirements=_req(links))
    want = _magnitude(_sequential(links, x).cpu().numpy())
    assert got.dtype == torch.float32 and got.shape == x.shape
    assert_bitwise(got, want, _ids(links))


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("links", "rtol"), CHAINS, ids=lambda v: _ids(v))
def test_chain_matches_the_host_chain(links, rtol, dtype) -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = _x(SHAPES[0], dtype)
    got = (
        degrade_chain(links, torch.from_numpy(x).cuda(), SEED, requirements=_req(links))
        .cpu()
        .numpy()
    )
    assert_close(got, _host(links, x), rtol, _ids(links))


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
def test_one_link_is_the_single_call(dtype) -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = torch.from_numpy(_x(SHAPES[0], dtype)).cuda()
    got = degrade_chain([("recon_apodization", 0.8)], x, SEED)
    single = gpu.degrade(REG, "recon_apodization", x, 0.8, SEED)
    want = single if dtype == "float32" else torch.from_numpy(_magnitude(single.cpu().numpy()))
    assert_bitwise(got, want, "one link")


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("axis", ["correlated_coil_noise", "rigid_motion"])
def test_theta_zero_leaves_the_magnitude(axis, dtype) -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = _x(SHAPES[0], dtype)
    got = degrade_chain(
        [(axis, 0.0), ("rigid_motion", 0.0)],
        torch.from_numpy(x).cuda(),
        SEED,
        requirements=_req([(axis, 0.0)]),
    )
    assert_close(got, _magnitude(x.astype(np.complex64)), 1e-6, f"{axis} theta 0")


@GPU
def test_output_is_a_nonnegative_float32_magnitude() -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = torch.from_numpy(_x(SHAPES[0], "complex64")).cuda()
    out = torch.empty(x.shape, dtype=torch.float32, device="cuda")
    assert degrade_chain(CHAINS[1][0], x, SEED, out=out, requirements=("multicoil",)) is out
    assert out.dtype == torch.float32 and bool((out >= 0).all())


@GPU
def test_chain_workspace_holds_the_largest_link_and_two_buffers() -> None:
    gpu.init()
    links, shape = CHAINS[2][0], SHAPES[0]
    one = [
        nat.gpu_degrade_workspace(REG, a, list(shape), "complex64", 0, t, SEED) for a, t in links
    ]
    ws = nat.gpu_degrade_chain_workspace(links, list(shape), "complex64", 0, SEED)
    assert ws >= max(one) + 2 * 8 * int(np.prod(shape))


@GPU
def test_chain_is_deterministic_and_never_syncs() -> None:
    from spectramr_io.gpu_chain import degrade_chain

    links = CHAINS[2][0]
    x = torch.from_numpy(_x(SHAPES[0], "complex64")).cuda()
    degrade_chain(
        links, x, SEED, requirements=_req(links)
    )  # compile and plan outside the sync check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = degrade_chain(links, x, SEED, requirements=_req(links))
        b = degrade_chain(links, x, SEED, requirements=_req(links))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(a, b, "chain")


@GPU
def test_the_host_chain_refuses_before_anything_is_enqueued() -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = torch.zeros(1, 2, 8, 8, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="at least one link"):
        degrade_chain([], x, SEED)
    with pytest.raises(ValueError, match="not a known degradation"):
        degrade_chain([("not_an_axis", 0.5)], x, SEED)
    with pytest.raises(ValueError, match="theta"):
        degrade_chain([("recon_apodization", 1.5)], x, SEED)
    with pytest.raises(ValueError, match="requires input multicoil"):
        degrade_chain([("correlated_coil_noise", 0.5)], x, SEED)


OPT_LINKS = [
    ("recon_apodization", 0.8, {"window": "hann", "max_strength": 0.7}),
    ("t2star_blur", 0.5, {"max_readout_over_t2": 2.0}),
]


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
def test_link_options_equal_the_sequential_single_calls_with_them(dtype) -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = torch.from_numpy(_x(SHAPES[0], dtype)).cuda()
    got = degrade_chain(OPT_LINKS, x, SEED)
    z = x.to(torch.complex64)
    for axis, theta, opts in OPT_LINKS:
        z = gpu.degrade(REG, axis, z, theta, SEED, options=opts)
    assert_bitwise(got, _magnitude(z.cpu().numpy()), "link options")
    plain = degrade_chain([(a, t) for a, t, _ in OPT_LINKS], x, SEED)
    assert not torch.equal(got, plain)


@GPU
def test_link_options_match_the_host_chain() -> None:
    from spectramr_io.degradation_chain import ChainLink, DegradationChain
    from spectramr_io.gpu_chain import degrade_chain

    x = _x(SHAPES[0], "complex64")
    host = DegradationChain([ChainLink(a, t, o) for a, t, o in OPT_LINKS]).apply(x, seed=SEED)
    got = degrade_chain(OPT_LINKS, torch.from_numpy(x).cuda(), SEED).cpu().numpy()
    assert_close(got, host, 1e-4, "link options vs host")


@GPU
def test_a_bad_link_option_is_refused_before_anything_is_enqueued() -> None:
    from spectramr_io.gpu_chain import degrade_chain

    x = torch.zeros(1, 2, 8, 8, dtype=torch.complex64, device="cuda")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        degrade_chain([("recon_apodization", 0.5, {"nope": 1})], x, SEED)
    with pytest.raises(TypeError, match="window"):
        degrade_chain([("recon_apodization", 0.5, {"window": 3.0})], x, SEED)
