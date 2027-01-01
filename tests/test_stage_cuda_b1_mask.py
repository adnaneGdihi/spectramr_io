"""The CUDA `DoubleAngleB1` (float64 bitwise, float32 within ACOS_B1_ULP: CUDA's acosf by the
2026-12-12 ruling) and `PhysicsInformedMasking` (bitwise) against the host stage on each item."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import ACOS_B1_ULP, assert_bitwise, assert_ulp, seed_specials

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3
LAYOUT = "bart_flip_layout"


def _shell(name, options):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _recon(dtype, chans, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, chans, 7, 6, 3), generator=g, dtype=torch.float64).to(dtype)
    x[0, 0].view(-1)[:9] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0,
                                         1e-45, -1e-40, 2.0, -5e-9], dtype=dtype)  # fmt: skip
    seed_specials(x)
    return x


def _b1_opts(flip):
    return {"key": "input", "output": "b1_map", "layout": LAYOUT, "flip_deg": flip}


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("flip", [60.0, 7.5])
def test_double_angle_b1_matches_the_host(dtype, stride, flip) -> None:
    opts, x = _b1_opts(flip), _recon(dtype, 2 * stride + 1)
    got, host = _b1_pair(x, stride, opts)
    if dtype == torch.float64:
        assert_bitwise(got, host, "b1_map")
    else:
        assert_ulp(got, host, ACOS_B1_ULP, "b1_map")


def _b1_pair(x, stride, opts):
    shell = _shell("DoubleAngleB1", opts)
    host = []
    for k in range(x.shape[0]):
        s = T.Subject(input=T.ScalarImage(tensor=x[k].clone()), **{LAYOUT: [2, stride]})
        out = nat.plane_stage_apply(shell, s, overrides=dict(opts))  # a built stage
        assert LAYOUT not in out
        host.append(out["b1_map"].data)
    host = torch.stack(host)
    meta = [{LAYOUT: [2, stride]} for _ in range(x.shape[0])]
    dev = gpu_stage.stage("DoubleAngleB1", {"input": x.cuda()}, opts, image="input", meta=meta)
    got = dev["b1_map"].cpu()
    assert (got.shape, got.dtype) == (host.shape, host.dtype) and LAYOUT not in dev
    return got, host


@GPU
@pytest.mark.parametrize("flip", [60.0, 7.5])
def test_double_angle_b1_float32_sweep_is_within_the_pinned_bound(flip) -> None:
    # S_0 = 0.5 makes the f32 denominator exactly 1, so q is the swept value itself: 4M evenly
    # spaced in [-1, 1], plus both ends' neighbours, zeros, subnormals and out-of-range values.
    n = 2048 * 2048
    q = torch.linspace(-1.0, 1.0, n, dtype=torch.float64).to(torch.float32)
    one = torch.tensor(1.0)
    edge = torch.tensor([0.0, -0.0, 1e-45, -1e-45, 1e-38, -1e-38, 1.0, -1.0, 1.5, -1.5,
                         float("inf"), -float("inf"), float("nan"),
                         torch.nextafter(one, torch.tensor(0.0)).item(),
                         -torch.nextafter(one, torch.tensor(0.0)).item()])  # fmt: skip
    q[: edge.numel()] = edge
    x = torch.stack([torch.full((n,), 0.5), q]).reshape(1, 2, 2048, 2048, 1)
    got, host = _b1_pair(x, 1, _b1_opts(flip))
    top = assert_ulp(got, host, ACOS_B1_ULP, "b1_map sweep")
    print(f"ACOS_B1 flip={flip} measured max ulp {top} over {n} lanes (pin {ACOS_B1_ULP})")


@GPU
def test_double_angle_b1_raises_the_hosts_errors() -> None:
    x = torch.rand((B, 4, 4, 4, 2), device="cuda")
    with pytest.raises(ValueError, match="requires >= 2 flip measurements; got 1"):
        gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(60.0), meta=[{LAYOUT: [1, 1]}] * B)
    with pytest.raises(ValueError, match="holds no 2 flip channels at stride 3"):
        gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(60.0), meta=[{LAYOUT: [2, 3]}] * B)
    with pytest.raises(ValueError, match='stamps "bart_flip_layout" but no flip_deg'):
        gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(None), meta=[{LAYOUT: [2, 1]}] * B)
    none = gpu_stage.stage("DoubleAngleB1", {"input": x}, _b1_opts(None), meta=[{}] * B)
    assert "b1_map" not in none


def _masking(**kw):
    from spectramr.data.plane.project import PhysicsInformedMasking

    return PhysicsInformedMasking(acceleration=4, mask_direction="y", **kw)


def _kspace(dtype, shape=(4, 16, 12, 2), seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64).to(dtype)
    seed_specials(x)
    x.view(-1)[:4] = torch.tensor([float("nan"), float("inf"), -0.0, -float("inf")], dtype=dtype)
    return x


def _host_masking(stage, entries):
    outs = []
    for k in range(B):
        s = T.Subject(**{n: T.ScalarImage(tensor=v[k].clone()) for n, v in entries.items()})
        outs.append(stage(s))
    return outs


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("target", [None, "real", "complex"])
@pytest.mark.parametrize("pattern", ["random_cartesian", "variable_density_1d"])
def test_physics_masking_is_bitwise_the_host(dtype, target, pattern) -> None:
    stage = _masking(sampling_pattern=pattern)
    entries = {"kspace": _kspace(dtype)}
    if target == "real":
        entries["target"] = _kspace(dtype, seed=2)
    elif target == "complex":
        cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
        entries["target"] = torch.complex(_kspace(torch.float64, (2, 16, 12, 2), 3),
                                          _kspace(torch.float64, (2, 16, 12, 2), 4)).to(cdt)
    host = _host_masking(stage, entries)
    dev = gpu_stage.stage("PhysicsInformedMasking", {k: v.cuda() for k, v in entries.items()},
                          stage._plane_options(), image="kspace")  # fmt: skip
    for key in ["input", "measured_kspace", "target", "mask"]:
        want = torch.stack([h[key].data for h in host])
        got = dev[key].cpu()
        assert (got.shape, got.dtype) == (want.shape, want.dtype), key
        assert_bitwise(got, want, key)
    want = torch.stack([torch.as_tensor(h["realised_acceleration"]) for h in host])
    assert_bitwise(dev["realised_acceleration"].cpu(), want, "realised_acceleration")


@GPU
def test_physics_masking_raises_the_hosts_errors_and_skips_without_kspace() -> None:
    stage = _masking()
    with pytest.raises(ValueError, match="must be even for Re/Im pairs. Got 3"):
        gpu_stage.stage("PhysicsInformedMasking", {"kspace": torch.rand((B, 3, 8, 8, 1),
                        device="cuda")}, stage._plane_options(), image="kspace")  # fmt: skip
    x = torch.rand((B, 2, 8, 8, 1), device="cuda")
    out = gpu_stage.stage("PhysicsInformedMasking", {"input": x}, stage._plane_options())
    assert set(out) == {"input"}


def _lattice(axis, r=2.0, cf=0.25):
    core = nat.LoaderMaskCore(r, cf, axis, "equispaced", 0)
    return _shell("PhysicsInformedMasking", {"mask": core})


def _padded(dtype, axis, windows, d=2, seed=5):
    """Three items `(2C, 24, 32, D)`, zero outside each item's own window of the line axis."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, 6, 24, 32, d), generator=g, dtype=torch.float64).to(dtype)
    n, dim = (24, 2) if axis == "y" else (32, 3)
    for k, (lo, hi) in enumerate(windows):
        off = [i for i in range(n) if not lo <= i < hi]
        x[k].index_fill_(dim - 1, torch.tensor(off, dtype=torch.long), 0.0)
    return x


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("r", [2.0, 3.0])
@pytest.mark.parametrize("target", [None, "complex"])
def test_equispaced_masking_is_bitwise_the_host_on_items_with_their_own_window(
    dtype, axis, r, target
) -> None:
    n = 24 if axis == "y" else 32
    x = _padded(dtype, axis, [(3, n - 2), (0, n), (6, n - 5)])
    # A line with energy in one coil's imaginary part and one slice only is acquired.
    at = (0, 5, 2, 7, 1) if axis == "y" else (0, 5, 7, 2, 1)
    x[at] = 1e-3
    entries = {"kspace": x}
    if target:
        cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
        entries["target"] = torch.complex(x[:, :3], x[:, 3:]).to(cdt)
    stage = _lattice(axis, r)
    host = _host_masking(stage, entries)
    dev = gpu_stage.stage("PhysicsInformedMasking", {k: v.cuda() for k, v in entries.items()},
                          stage._plane_options(), image="kspace")  # fmt: skip
    for key in ["input", "measured_kspace", "target", "mask"]:
        assert_bitwise(dev[key].cpu(), torch.stack([h[key].data for h in host]), key)
    want = torch.stack([torch.as_tensor(h["realised_acceleration"]) for h in host])
    assert_bitwise(dev["realised_acceleration"].cpu(), want, "realised_acceleration")
    masks = [h["mask"].data for h in host]
    assert not torch.equal(masks[0], masks[1]) and not torch.equal(masks[1], masks[2])


@GPU
@pytest.mark.parametrize(
    ("window", "said", "plan"),
    [
        ((0, 0), "no phase-encode line", {}),
        ((18, 32), "outside the acquired lines", {}),
        (None, "gap", {}),
        ((2, 20), "nothing would be sampled", {"r": 24.0, "cf": 0.0}),
    ],
)
def test_equispaced_masking_raises_the_hosts_refusal_for_one_bad_item(window, said, plan) -> None:
    good = (2, 30)
    x = _padded(torch.float32, "x", [good, window or good, good])
    if window is None:
        x[1, :, :, 9] = 0.0
    stage = _lattice("x", **plan)
    with pytest.raises(ValueError, match=said) as host:
        _host_masking(stage, {"kspace": x})
    with pytest.raises(ValueError, match=said) as dev:
        gpu_stage.stage("PhysicsInformedMasking", {"kspace": x.cuda()}, stage._plane_options(),
                        image="kspace").check()  # fmt: skip
    assert str(host.value).split(": ", 1)[1] in str(dev.value)


def test_the_equispaced_mask_core_refuses_a_broken_step_and_pickles() -> None:
    import pickle

    with pytest.raises(ValueError, match="integer acceleration"):
        nat.LoaderMaskCore(2.5, 0.25, "x", "equispaced", 0)
    core = nat.LoaderMaskCore(2.0, 0.25, "x", "equispaced", 0)
    assert pickle.loads(pickle.dumps(core)).realised(4, 32) == core.realised(4, 32) == 32 / 20
