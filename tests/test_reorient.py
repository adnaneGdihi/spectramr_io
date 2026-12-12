"""``spectramr_io.reorient.canonical_tensor``: ``as_closest_canonical`` as a CPU / CUDA tensor op.

The reference is nibabel itself (all 48 axis permutation x flip orientations, several dtypes,
leading batch / channel dims) and the host ``header.canonical``. The CUDA tests need a
``--features cuda`` wheel and a GPU; the CUDA path is pure data movement, so it must be bitwise
the CPU path. The planted tests hand the native calls a wrong orientation and require the
nibabel comparison to fail, so the comparison is shown able to fail.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
nib = pytest.importorskip("nibabel")
torch = pytest.importorskip("torch")
from spectramr_io import coverage, gpu, header, reorient  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
PERMS = list(itertools.permutations(range(3)))
FLIPS = list(itertools.product([False, True], repeat=3))
ORIENTS = [(w, f) for w in PERMS for f in FLIPS]
SHAPE = (5, 6, 7)
NIB_DTYPES = ["uint8", "int8", "int16", "uint16", "int32", "int64", "float32", "float64",
              "complex64", "complex128"]  # fmt: skip
CUDA_DTYPES = [torch.uint8, torch.int16, torch.float32, torch.float64, torch.complex64,
               torch.complex128, torch.bfloat16, torch.bool]  # fmt: skip
TORCH_ONLY = [torch.float16, torch.bfloat16, torch.bool]


def affine(w, flips):
    """Index axis ``a`` runs along world axis ``w[a]``, negatively when ``flips[a]``."""
    a = np.zeros((4, 4))
    for k, zoom in enumerate((1.5, 2.0, 2.5)):
        a[w[k], k] = -zoom if flips[k] else zoom
    a[:3, 3] = (10.0, -20.5, 7.25)
    a[3, 3] = 1.0
    return a


def volume(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt.kind == "c":
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dt)
    if dt.kind == "f":
        return rng.standard_normal(shape).astype(dt)
    info = np.iinfo(dt)
    return rng.integers(info.min, info.max, shape, dtype=dt, endpoint=True)


def nib_ref(x, aff):
    """nibabel's ``as_closest_canonical`` on each trailing (X, Y, Z) volume of ``x``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outs = []
        for v in x.reshape(-1, *x.shape[-3:]):
            img = nib.as_closest_canonical(nib.Nifti1Image(v, aff, dtype=v.dtype))
            outs.append(np.asarray(img.dataobj))
        new_aff = img.affine
    out = np.stack(outs).reshape(*x.shape[:-3], *outs[0].shape)
    return out, new_aff


def bits(a):
    a = np.ascontiguousarray(a)
    return a.dtype, a.shape, a.view(np.uint8).tobytes()


def tbits(t):
    t = t.cpu()
    return t.dtype, tuple(t.shape), t.reshape(-1).view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("dtype", NIB_DTYPES)
@pytest.mark.parametrize("w,flips", ORIENTS)
def test_numpy_equals_nibabel_for_all_48_orientations(w, flips, dtype):
    aff = affine(w, flips)
    x = volume(SHAPE, dtype)
    got, got_aff, stamp = reorient.canonical_tensor(x, aff)
    want, want_aff = nib_ref(x, aff)
    assert bits(got) == bits(want) and stamp == "cpu"
    assert got_aff.dtype == np.float64 and got_aff.shape == (4, 4)
    np.testing.assert_allclose(got_aff, want_aff, rtol=1e-12, atol=1e-12)
    host, host_aff = header.canonical(x, aff)
    assert bits(got) == bits(host) and np.array_equal(got_aff, host_aff)


@pytest.mark.parametrize("lead", [(), (3,), (2, 3)])
@pytest.mark.parametrize("w,flips", ORIENTS[::5])
def test_leading_batch_and_channel_dims_are_carried(w, flips, lead):
    aff = affine(w, flips)
    x = volume((*lead, *SHAPE), "float32", seed=1)
    got, got_aff, _ = reorient.canonical_tensor(x, aff)
    want, want_aff = nib_ref(x, aff)
    assert bits(got) == bits(want)
    np.testing.assert_allclose(got_aff, want_aff, rtol=1e-12, atol=1e-12)


def test_an_oblique_affine_takes_its_dominant_axes():
    aff = np.array([[0, -1.2, 0.3, 10], [0.9, 0, 0.1, -20.5], [0.2, 0.1, 2.5, 7.25], [0, 0, 0, 1]])
    x = volume(SHAPE, "int16")
    got, got_aff, _ = reorient.canonical_tensor(x, aff)
    want, want_aff = nib_ref(x, aff)
    assert bits(got) == bits(want)
    np.testing.assert_allclose(got_aff, want_aff, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [*TORCH_ONLY, torch.complex64, torch.int16, torch.float64])
@pytest.mark.parametrize("w,flips", ORIENTS[::7])
def test_torch_cpu_equals_flip_then_permute(w, flips, dtype):
    aff = affine(w, flips)
    x = torch.from_numpy(volume((2, *SHAPE), "int16", seed=2)).to(dtype)
    if dtype == torch.bool:
        x = x > 0
    got, got_aff, stamp = reorient.canonical_tensor(x, aff)
    perm, fl, want_aff = native.reorient_plan(aff, SHAPE)
    ref = x.flip([1 + a for a in range(3) if fl[a]]).permute(0, *(1 + p for p in perm))
    assert tbits(got) == tbits(ref.contiguous()) and stamp == "cpu"
    assert got.is_contiguous() and got.device == x.device and np.array_equal(got_aff, want_aff)


def test_the_result_is_always_a_fresh_copy_and_non_contiguous_input_works():
    ras = np.diag([1.0, 1.0, 1.0, 1.0])
    x = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
    y, aff, _ = reorient.canonical_tensor(x, ras)
    assert y.data_ptr() != x.data_ptr() and torch.equal(y, x) and np.array_equal(aff, ras)
    xt = x.permute(2, 0, 1)
    lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    y, _, _ = reorient.canonical_tensor(xt, lps)
    assert torch.equal(y, xt.contiguous().flip(0, 1))
    n = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    assert not np.shares_memory(reorient.canonical_tensor(n, ras)[0], n)


def test_nan_payloads_and_signed_zeros_survive():
    raw = np.array([0x7FC00001, 0xFFC12345, 0x80000000, 0x7F800000] * 6, dtype=np.uint32)
    x = torch.from_numpy(raw.view(np.float32).reshape(2, 3, 4))
    y, _, _ = reorient.canonical_tensor(x, np.diag([-1.0, 1.0, -1.0, 1.0]))
    assert tbits(y) == tbits(x.flip(0, 2))


def test_refusals():
    ras = np.eye(4)
    with pytest.raises(ValueError, match="three spatial axes"):
        reorient.canonical_tensor(torch.zeros(3, 4), ras)
    with pytest.raises(ValueError, match="4x4"):
        reorient.canonical_tensor(torch.zeros(3, 4, 5), np.eye(3))
    with pytest.raises(ValueError, match="non-finite"):
        reorient.canonical_tensor(torch.zeros(3, 4, 5), np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="autograd"):
        reorient.canonical_tensor(torch.zeros(3, 4, 5, requires_grad=True), ras)
    with pytest.raises(TypeError):
        reorient.canonical_tensor([[[1]]], ras)
    with pytest.raises(TypeError, match="objects"):
        reorient.canonical_tensor(np.empty((2, 2, 2), dtype=object), ras)
    with pytest.raises(NotImplementedError, match="meta"):
        reorient.canonical_tensor(torch.zeros(3, 4, 5, device="meta"), ras)
    with pytest.raises(ValueError, match="permutation"):
        native.reorient_cpu(np.zeros(8, "u1"), np.zeros(8, "u1"), 1, 1, (2, 2, 2), (0, 0, 2),
                            (False,) * 3)  # fmt: skip
    with pytest.raises(ValueError, match="bytes"):
        native.reorient_cpu(np.zeros(7, "u1"), np.zeros(8, "u1"), 1, 1, (2, 2, 2), (0, 1, 2),
                            (False,) * 3)  # fmt: skip
    empty, _, _ = reorient.canonical_tensor(torch.zeros(2, 0, 4, 5), np.diag([-1.0, 1, 1, 1]))
    assert tuple(empty.shape) == (2, 0, 4, 5)


@pytest.mark.parametrize("w,flips", ORIENTS)
def test_planted_wrong_orientation_is_caught_on_the_host(w, flips):
    aff = affine(w, flips)
    x = volume(SHAPE, "int16")
    perm, fl, _ = native.reorient_plan(aff, SHAPE)
    want, _ = nib_ref(x, aff)
    wrong_flip = (not fl[0], fl[1], fl[2])
    wrong_perm = (perm[1], perm[0], perm[2])
    for p, f in [(perm, wrong_flip), (wrong_perm, fl)]:
        shape = tuple(SHAPE[a] for a in p)
        out = np.empty(shape, "int16")
        native.reorient_cpu(x.reshape(-1).view("u1"), out.reshape(-1).view("u1"), 2, 1, SHAPE, p, f)
        assert out.shape != want.shape or not np.array_equal(out, want)


def test_the_coverage_table_names_a_cpu_and_a_cuda_path_per_op():
    assert native.reorient_backends()[0] == "cpu"
    assert ("cuda" in native.reorient_backends()) == gpu.available()
    for op, paths in coverage.TENSOR_OPS.items():
        assert callable(getattr(native, paths["cpu"])), op
        if "cuda" in paths and gpu.available():
            assert callable(getattr(native, paths["cuda"])), op
    lacking = {op for op, paths in coverage.TENSOR_OPS.items() if "cuda" not in paths}
    assert lacking == set(coverage.MISSING_CUDA), (
        "list every op without a CUDA path, and only those"
    )
    assert all(coverage.MISSING_CUDA.values()), "each listed op needs a reason"
    assert len(coverage.MISSING_CUDA) <= 0, "the ceiling only moves down"
    assert "reorient" in coverage.TENSOR_OPS and "cuda" in coverage.TENSOR_OPS["reorient"]


# ---- CUDA ----------------------------------------------------------------------------------


def cuda_case(w, flips, dtype, lead=(2,)):
    aff = affine(w, flips)
    x = torch.from_numpy(volume((*lead, *SHAPE), "int16", seed=3)).to(dtype)
    if dtype == torch.bool:
        x = x > 0
    return aff, x


@GPU
@pytest.mark.parametrize("dtype", CUDA_DTYPES)
@pytest.mark.parametrize("w,flips", ORIENTS)
def test_cuda_is_bitwise_the_cpu_path_and_stays_on_the_device(w, flips, dtype):
    aff, x = cuda_case(w, flips, dtype)
    want, want_aff, cpu_stamp = reorient.canonical_tensor(x, aff)
    got, got_aff, stamp = reorient.canonical_tensor(x.cuda(), aff)
    assert got.device.type == "cuda" and got.is_contiguous() and stamp == "cuda"
    assert cpu_stamp == "cpu" and np.array_equal(got_aff, want_aff)
    assert tbits(got) == tbits(want)


@GPU
@pytest.mark.parametrize("w,flips", ORIENTS)
def test_cuda_equals_nibabel_with_batch_and_channel_dims(w, flips):
    aff = affine(w, flips)
    x = volume((2, 3, *SHAPE), "float32", seed=4)
    got, got_aff, _ = reorient.canonical_tensor(torch.from_numpy(x).cuda(), aff)
    want, want_aff = nib_ref(x, aff)
    assert bits(got.cpu().numpy()) == bits(want)
    np.testing.assert_allclose(got_aff, want_aff, rtol=1e-12, atol=1e-12)


@GPU
@pytest.mark.parametrize("w,flips", ORIENTS)
def test_planted_wrong_orientation_is_caught_on_the_device(w, flips):
    aff = affine(w, flips)
    x = torch.from_numpy(volume(SHAPE, "int16")).cuda()
    perm, fl, _ = native.reorient_plan(aff, SHAPE)
    want, _ = nib_ref(x.cpu().numpy(), aff)
    gpu.init()
    stream = torch.cuda.current_stream().cuda_stream
    for p, f in [(perm, (not fl[0], fl[1], fl[2])), ((perm[1], perm[0], perm[2]), fl)]:
        out = torch.empty(tuple(SHAPE[a] for a in p), dtype=x.dtype, device=x.device)
        native.gpu_reorient(x.device.index, stream, x.data_ptr(), out.data_ptr(), 2, 1, SHAPE, p, f)
        got = out.cpu().numpy()
        assert got.shape != want.shape or not np.array_equal(got, want)


@GPU
def test_cuda_refuses_what_it_cannot_do_without_touching_the_host():
    gpu.init()
    x = torch.zeros(4, 4, 4, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        native.gpu_reorient(0, 0, x.data_ptr(), x.data_ptr(), 4, 1, (4, 4, 4), (0, 1, 2),
                            (False,) * 3)  # fmt: skip
    with pytest.raises(ValueError, match="aligned"):
        native.gpu_reorient(0, 0, x.data_ptr() + 1, x.data_ptr() + 1024, 4, 1, (1, 1, 1),
                            (0, 1, 2), (False,) * 3)  # fmt: skip


@GPU
def test_cuda_64_bit_indexing_past_two_to_the_31_elements():
    n = 1300  # 1300**3 elements exceed int32
    x = torch.randint(0, 256, (1, n, n, n), dtype=torch.uint8, device="cuda")
    aff = affine((2, 0, 1), (True, False, True))
    got, _, stamp = reorient.canonical_tensor(x, aff)
    perm, fl, _ = native.reorient_plan(aff, (n, n, n))
    ref = x.flip([1 + a for a in range(3) if fl[a]]).permute(0, *(1 + p for p in perm))
    assert stamp == "cuda" and torch.equal(got, ref.contiguous())
