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
    """The host-collated batch of stage `name` and the device batch."""
    import _heads_cases as H
    from spectramr_io import gpu_stage

    ids = [f"f{k}" for k in range(len(stamps))]
    host = []
    for k, st in enumerate(stamps):
        fields = {key: T.ScalarImage(tensor=v[k].clone()) for key, v in entries.items()}
        sub = T.Subject(**fields, **st, file_id=ids[k])
        with T.draw_scope(ids[k], pass_index=0, seed=13):
            if name in H.DATASET_LEVEL:
                host.append(nat.plane_stage_apply(_shell(name, opts), sub, overrides=dict(opts)))
            else:
                host.append(_shell(name, opts)(sub))
    want = nat.plane_collate(host)
    batch = {k: v.cuda() for k, v in entries.items()}
    meta = [{"file_id": ids[k], **st} for k, st in enumerate(stamps)]
    seeds = [nat.plane_draw_seed(13, 0, f, name, "0") for f in ids]
    dev = gpu_stage.stage(name, batch, opts, image=next(iter(entries)), seeds=seeds, meta=meta)
    for key in [*stamps[0], "file_id"]:  # the caller's meta stays with the caller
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


def _fft2c(z, inverse=False):
    f = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(f(np.fft.ifftshift(z, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_per_key_image_is_the_host_move_without_its_transforms(dtype) -> None:
    """The host moves through ifft2c, fourier_shift (fft2c, ramp, ifft2c) and fft2c; the four
    centred transforms cancel, so the device applies the ramp alone, within their rounding."""
    import _heads_cases as H
    from spectramr_io import gpu_stage

    x = H._x((3, 8, 6, 1), dtype)
    shifts = [np.array([[0.25, -1.5]]), np.array([[0.0, 0.0]])]
    opts = {"mode": "per_key_image", "keys": ["k"], "shifts": "_s"}
    dev = gpu_stage.stage("RepetitionRegister", {"k": x.cuda()}, opts, image="k",
                          meta=[{"_s": s} for s in shifts])["k"].cpu().numpy()  # fmt: skip
    real = np.float32 if dtype == torch.complex64 else np.float64
    for b, s in enumerate(shifts):
        z = x[b, ..., 0].numpy().astype(np.complex128)
        dy, dx = (float(np.float32(v)) for v in s[0])
        if (dy, dx) == (0.0, 0.0):
            assert H.same_bits(torch.from_numpy(dev[b]), x[b]), b
            continue
        f32 = np.float32
        fy = (np.arange(8, dtype=f32) - f32(4)) / f32(8)
        fx = (np.arange(6, dtype=f32) - f32(3)) / f32(6)
        phi = f32(-2 * np.pi) * ((f32(0) + fy[:, None] * f32(dy)) + fx[None, :] * f32(dx))
        ramp = np.cos(phi.astype(np.float64)).astype(f32) + 1j * np.sin(phi.astype(np.float64)).astype(f32)
        img = _fft2c(z, inverse=True)  # ifft2c, then fourier_shift's fft2c, ramp, ifft2c, then fft2c
        want = _fft2c(_fft2c(_fft2c(img) * ramp, inverse=True))
        tol = (2e-5 if real is np.float32 else 1e-6) * np.abs(want).max()
        np.testing.assert_allclose(dev[b, ..., 0], want, atol=tol, rtol=0)


def _moved_stack(n, s, c, h, w, shifts, dtype, seed=0):
    """`n` repetitions of one smooth k-space volume, repetition i moved by shifts[i] pixels."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    img = np.exp(-((yy - h / 2 - 1.3) ** 2 + (xx - w / 2 + 0.7) ** 2) / 6.0)
    img = img[None, None] * (1 + 0.1 * g.standard_normal((s, c, h, w)))
    k = _fft2c(img.astype(np.complex128))
    fy = (np.arange(h) - h // 2) / h
    fx = (np.arange(w) - w // 2) / w
    reps = [k * np.exp(-2j * np.pi * (fy[:, None] * dy + fx[None, :] * dx)) for dy, dx in shifts]
    return torch.from_numpy(np.concatenate(reps).astype(dtype))


@GPU
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_estimate_on_the_device_is_the_host_estimate(dtype) -> None:
    """The device estimates the group's shifts (cross-power, coarse surface through cuFFT, the
    75 x 75 refinement) and applies them: within the ramp's 2 ulps of the host's estimate."""
    import _heads_cases as H

    n, s, c, h, w = 3, 6, 2, 16, 18
    x = torch.stack([_moved_stack(n, s, c, h, w, [(0, 0), (1.26, -2.5), (-0.74, 0.32)], dtype),
                     _moved_stack(n, s, c, h, w, [(0, 0), (0.5, 0.5), (3.1, -1.02)], dtype, 1)])  # fmt: skip
    st = [{"_g_order": o, "_g_context": "c", "_g_files": ["a", "b", None]} for o in ([1, 0, 2], [0, 2, 1])]
    opts = {"mode": "onto_input_kspace", "source": "estimate", "groups": ["_g"], "registration": "translation"}
    _, want, dev = _both("RepetitionRegister", opts, {"_g": x}, st)
    assert H.ulps(dev["_g"].cpu(), want["_g"]) <= 2


@GPU
def test_a_window_served_as_known_needs_the_memo() -> None:
    from spectramr_io import gpu_stage

    x = torch.zeros((1, 3, 1, 4, 4), dtype=torch.complex64, device="cuda")
    opts = {"mode": "onto_input_kspace", "source": "estimate", "groups": ["_g"], "registration": "translation"}
    meta = [{"_g_order": [0, 1, 2], "_g_context": "c", "_g_files": ["a", "b", "c"], "_g_window": None}]
    with pytest.raises(RuntimeError, match="said the shifts were known"):
        gpu_stage.stage("RepetitionRegister", {"_g": x}, opts, image="_g", meta=meta)


@GPU
@pytest.mark.parametrize("compute", ["float32", "float64"])
def test_four_d_echoes_stack_on_their_first_axis_bitwise(compute) -> None:
    """A 4-D echo concatenates on its first spatial axis (the owner's quirk); every read dtype
    casts as the host's `as` cast."""
    import _heads_cases as H

    g = torch.Generator().manual_seed(3)
    e = [(torch.randn((2, 3, 4, 5), generator=g, dtype=torch.float64) * 1e3).to(dt)
         for dt in (torch.float64, torch.int16, torch.int64)]  # fmt: skip
    opts = {"echoes": e, "compute": compute, "te_len": None, "validate": True}
    _, want, dev = _both("BundleMultiEcho", opts, {"aux": H._x((1, 2, 2, 2))}, [{}, {}])
    assert set(dev) == set(want), (sorted(dev), sorted(want))
    for k in ("input", "n_echoes"):
        assert H.same_bits(dev[k] if torch.is_tensor(dev[k]) else dev[k]["data"], want[k]), k


@GPU
def test_a_te_count_that_disagrees_raises_before_launch() -> None:
    from spectramr_io import gpu_stage

    batch = {"input": torch.zeros((2, 3, 4, 4, 1), device="cuda")}
    opts = {"echoes": [], "compute": "float32", "te_len": 2, "validate": True}
    with pytest.raises(ValueError, match="3 channels but acquisition_metadata"):
        gpu_stage.stage("BundleMultiEcho", batch, opts)


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.int16])
def test_scout_image_window_and_sync_are_the_host_to_fft_rounding(dtype) -> None:
    import _heads_cases as H

    g = torch.Generator().manual_seed(5)
    x = (torch.randn((2, 2, 9, 8, 2), generator=g, dtype=torch.float64) * 100).to(
        dtype if not dtype.is_complex else torch.float32)
    if dtype.is_complex:
        x = torch.complex(x, x.flip(-2))
    rel = 1e-12 if dtype == torch.float64 else 2e-6
    if dtype in (torch.float32, torch.float64, torch.complex64):
        opts = {"scout_resolution": [5, 3], "domain": "image", "keys": ["input"]}
        _, want, dev = _both("ScoutAcquisitionTransform", opts, {"input": x}, [{}, {}])
        assert H.close(dev["scout"]["data"] if isinstance(dev["scout"], dict) else dev["scout"], want["scout"], rel)
    _, want, dev = _both("PhysicsSynchronization", {"source_key": "input", "kspace_key": "k"}, {"input": x}, [{}, {}])
    d = dev["k"]["data"] if isinstance(dev["k"], dict) else dev["k"]
    assert d.dtype == want["k"].dtype and H.close(d, want["k"], rel)


@GPU
@pytest.mark.parametrize("acceleration", [None, 1.0, 9.5])
def test_meta_task_is_the_host_to_fft_rounding(acceleration) -> None:
    import _heads_cases as H

    x = H._x((3, 20, 14, 2), torch.float64)
    _, want, dev = _both("MetaTaskUndersample", {"acceleration": acceleration}, {"hr": x}, [{}, {}])
    get = lambda k: dev[k]["data"] if isinstance(dev[k], dict) else dev[k]  # noqa: E731
    assert H.same_bits(get("task_target"), want["task_target"])
    assert H.close(get("task_input"), want["task_input"], 1e-12)


@GPU
@pytest.mark.parametrize("same", [False, True])
def test_homomorphic_float64_and_coinciding_keys(same) -> None:
    import _heads_cases as H

    x = H._x((2, 15, 10, 3), torch.float64).abs()
    opts = {"smoothness": 1.0, "kernel_size": 3, "foreground_fraction": 0.2, "image_key": "input",
            "store_bias_key": "input" if same else "bias"}  # fmt: skip
    _, want, dev = _both("HomomorphicBiasFieldCorrection", opts, {"input": x}, [{}, {}])
    get = lambda k: dev[k]["data"] if isinstance(dev[k], dict) else dev[k]  # noqa: E731
    assert set(dev) >= set(want)
    for key in want:
        if torch.is_tensor(want[key]) and want[key].is_floating_point():
            assert H.close(get(key), want[key], 1e-12), key


@GPU
@pytest.mark.parametrize("dtype", [torch.int16, torch.float64])
def test_graph_encoding_unpermuted_is_bitwise(dtype) -> None:
    import _heads_cases as H

    x = (H._x((1, 4, 7, 2)) * 100).to(dtype)
    opts = {"k_neighbors": 2, "max_nodes": 1000, "normalize_coords": False, "run_seed": None}
    _, want, dev = _both("GraphEncodingTransform", opts, {"kspace": x}, [{}, {}])
    for key in ("graph_nodes", "graph_h", "graph_w", "graph_k_neighbors"):
        assert H.same_bits(torch.as_tensor(dev[key]), torch.as_tensor(want[key])), key


@GPU
@pytest.mark.parametrize(("pe", "src", "maps", "half", "c"), [
    ("H", torch.float64, torch.complex64, False, 4), ("W", torch.float32, torch.complex128, False, 4),
    ("H", torch.float32, torch.complex64, True, 4), ("W", torch.float64, torch.complex64, True, 4),
    ("W", torch.float32, torch.complex64, False, 67)])  # fmt: skip
def test_operator_consistent_precisions_and_pe(pe, src, maps, half, c) -> None:
    """Both PE axes and compute precisions, a float16 key under either, and more coils than the
    device keeps in registers (67)."""
    import _heads_cases as H

    keys = ("k", "k2")
    n, d = (6, 3) if c < 64 else (4, 1)
    sub = {"k": H._x((2 * c, n, n, d), src, 1),
           "k2": H._x((2 * c, n, n, d), torch.float16 if half else src, 2),
           "sensitivity_complex": H._x((c, n, n, d), maps, 3),
           "sensitivity": H._x((c, n, n, d), maps, 4).abs()}
    stamps = [{"slice_index": 1}, {"slice_index": 2}]
    _, want, dev = _both("OperatorConsistentAugmentation", H.oca_opts(c, pe, keys), sub, stamps)
    get = lambda k: dev[k]["data"] if isinstance(dev[k], dict) else dev[k]  # noqa: E731
    rel = 1e-12 if src == torch.float64 or maps == torch.complex128 else 2e-6
    for key in keys:
        d, w = get(key), want[key]
        assert H.close(d.float(), w.float(), 2e-3) if w.dtype == torch.float16 else H.close(d, w, rel), key
    for key in ("sensitivity_complex", "sensitivity"):
        assert H.same_bits(get(key), want[key]), key
    assert dev["operator_consistent_augmentation_record"] == want["operator_consistent_augmentation_record"]
