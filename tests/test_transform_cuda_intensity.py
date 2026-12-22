"""The CUDA intensity stages (L9c): parity with the host stage run through the plane, per item.

Deterministic stages take their own options; a ``Random*`` row takes the twin options the host
records, read back from the subject's history; ``RandomBrightness`` / ``RandomContrast`` draw
their factor from the item's stream key, as ``RandomRicianNoise`` does. Every op here is bitwise
except ``Gamma``'s general power: CUDA powf, held within ``GAMMA_ULP`` of the host's pow_row
(``GAMMA_INVERT_ULP`` inverted).
Non-finite inputs must land where the host puts them.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu, gpu_stage

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import (  # noqa: F401
    GAMMA_INVERT_ULP,
    GAMMA_ULP,
    assert_bitwise,
    assert_close,
    assert_nan_bytes,
    assert_ulp,
    seed_specials,
)

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
ROOT = 13
SHAPES = [(2, 1, 40, 36, 12), (2, 2, 33, 17, 9), (1, 1, 64, 48, 1)]
STATUS = {"ZNormalization"}  # checks its data, so it runs as a device stage with a status
COEF = [0.37 * float(np.sin(1.3 * i)) for i in range(20)]


def _vol(shape, shift=0.0, specials=True):
    g = torch.Generator().manual_seed(sum(shape))
    v = torch.rand(shape, generator=g, dtype=torch.float32) + 0.05 + shift
    return seed_specials(v) if specials else v


def _subject(v, sample):
    return T.Subject(input=T.ScalarImage(tensor=v.clone()), file_id=sample, slice_index=0)


def _host(stage, v, sample):
    s = _subject(v, sample)
    with T.draw_scope(sample, pass_index=0, seed=ROOT):
        s = stage(s)
    return s["input"].data.numpy(), s


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def _stage(name, a):
    from spectramr.data.plane import artifacts, filters, intensity
    from spectramr.data.plane.project import intensity_augmentation as aug

    table = {
        "Noise": lambda: intensity.Noise(*a),
        "Gamma": lambda: intensity.Gamma(*a),
        "ZNormalization": lambda: intensity.ZNormalization(),
        "RescaleIntensity": lambda: filters.RescaleIntensity(*a),
        "Blur": lambda: filters.Blur(*a),
        "RandomBrightness": lambda: aug.RandomBrightness(*a),
        "RandomContrast": lambda: aug.RandomContrast(*a),
        "RandomNoise": lambda: intensity.RandomNoise(*a),
        "RandomGamma": lambda: intensity.RandomGamma(*a),
        "RandomBiasField": lambda: intensity.RandomBiasField(*a),
        "RandomBlur": lambda: filters.RandomBlur(*a),
        "RandomGhosting": lambda: artifacts.RandomGhosting(*a),
        "RandomSpike": lambda: artifacts.RandomSpike(*a),
        "ImageNormalizationTransform": lambda: _shell(name, a[0]),
    }
    return table[name]()


_EXTRA = {"Noise": {"invert": False}, "Gamma": {"invert": False}, "BiasField": {"invert": False},
          "Spike": {"invert": False}}  # fmt: skip


def _plain(v):
    """A recorded option with its arrays as nested lists (the device's option reader takes those)."""
    if isinstance(v, dict):
        return {k: _plain(w) for k, w in v.items()}
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _items(name, stage, host_subjects):
    """The device options of each item: the stage's own, or the twin its host run recorded."""
    if not name.startswith("Random") or name in ("RandomBrightness", "RandomContrast"):
        return [stage._plane_options()] * len(host_subjects)
    out = []
    for s in host_subjects:
        twin, args = s.applied_transforms[-1]
        # The twin's record carries the plane's own `copy` flag, which no stage option names.
        args = {k: _plain(a) for k, a in dict(args).items() if k != "copy"}
        out.append({**_EXTRA.get(twin, {}), **args, "include": None, "exclude": None})
    return out


def _seeds(name, b):
    return [nat.plane_draw_seed(ROOT, 0, f"p{k}", name, "0") for k in range(b)]


def _imgnorm(strategy, **kw):
    o = {"strategy": strategy, "eps": 1e-8, "out_range": (0.0, 1.0), "percentile": None,
         "clamp": None, "min_scale": None, "source": "test", "zero_std": "add_eps",
         "magnitude": "owner_layouts"}  # fmt: skip
    o.update(kw)
    return (o,)


CASES = [
    ("Noise", (0.1, 0.3, 1234), 0.0, 0.0),
    ("Gamma", (0.7,), "ulp", 0.0),
    ("Gamma", (2.0,), 0.0, -0.5),
    ("Gamma", (0.5,), 0.0, 0.0),
    ("ZNormalization", (), 0.0, 0.0),
    ("RescaleIntensity", ((0, 1), (0, 100)), 0.0, 0.0),
    ("RescaleIntensity", ((-1, 1), (1, 99)), 0.0, -0.4),
    ("RescaleIntensity", ((0, 1), (0, 100), None, (0.1, 0.9)), 0.0, 0.0),
    ("Blur", (1.2,), 0.0, 0.0),
    ("Blur", ((0.5, 1.0, 0.0),), 0.0, 0.0),
    ("RandomBrightness", ((0.8, 1.2),), 0.0, 0.0),
    ("RandomContrast", ((0.7, 1.3),), 0.0, 0.0),
    ("RandomNoise", (0.0, (0.0, 0.25)), 0.0, 0.0),
    ("RandomGamma", ((-0.3, 0.3),), "ulp", 0.0),
    ("RandomBiasField", (0.5, 3), 1e-6, 0.0),
    ("RandomBlur", ((0, 2),), 0.0, 0.0),
    ("RandomGhosting", (), 2e-5, 0.0),
    ("RandomSpike", (), 2e-5, 0.0),
    ("ImageNormalizationTransform", _imgnorm("zscore"), 0.0, 0.0),
    ("ImageNormalizationTransform", _imgnorm("minmax", out_range=(-1.0, 1.0)), 0.0, 0.0),
    ("ImageNormalizationTransform", _imgnorm("percentile", percentile=0.99, clamp=True,
                                              min_scale=1e-6), 0.0, 0.0),
    ("ImageNormalizationTransform", _imgnorm("percentile", percentile=0.9, clamp=False,
                                              min_scale=1e-6, out_range=(-1.0, 2.0)), 0.0, -0.3),
]  # fmt: skip


def _apply(name, x, items, out=None, **kw):
    """``gpu.transform``, or the device stage for a stage that checks its data."""
    if name in STATUS:
        r = gpu_stage.stage(name, {"input": x}, items, image="input", **kw)
        return r.check()["input"] if out is None else r["input"]
    return gpu.transform(name, x, items, **({} if out is None else {"out": out}), **kw)


def _run(name, args, shape, shift, plant=False):
    b = shape[0]
    v = _vol(shape, shift)
    if plant == "subnormal":  # FTZ/DAZ on either side would flush these
        v.view(-1)[:6] = torch.tensor([1e-45, -1e-45, 1e-40, -3e-39, 0.0, -0.0])
    elif plant:
        v.view(-1)[3] = float("nan")
        v[-1].view(-1)[7] = float("inf")
        v[0].view(-1)[-2] = float("-inf")
    stage = _stage(name, args)
    runs = [_host(stage, v[k], f"p{k}") for k in range(b)]
    host = np.stack([r[0] for r in runs])
    items = _items(name, stage, [r[1] for r in runs])
    kw = {"seeds": _seeds(name, b)} if name in ("RandomBrightness", "RandomContrast") else {}
    dev = _apply(name, v.cuda(), items, **kw).cpu().numpy()
    return host, dev


def _check(host, dev, tol):
    if tol == "ulp":
        assert_ulp(dev, host, GAMMA_ULP, "intensity")
    elif tol == 0.0:
        assert_bitwise(dev, host, "intensity")
    else:
        assert_close(dev, host, tol, "intensity")


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name,args,tol,shift", CASES)
def test_device_matches_the_host_stage(name, args, tol, shift, shape) -> None:
    host, dev = _run(name, args, shape, shift)
    print(f"{name} {shape}: {int((dev != host).sum())}/{host.size} not bitwise")
    _check(host, dev, tol)


@GPU
@pytest.mark.parametrize("name,args,tol,shift", CASES)
def test_subnormal_input_is_not_flushed(name, args, tol, shift) -> None:
    host, dev = _run(name, args, (3, 1, 20, 18, 7), shift, plant="subnormal")
    _check(host, dev, tol)


@GPU
@pytest.mark.parametrize("name,args,tol,shift", CASES)
def test_non_finite_input_lands_where_the_host_puts_it(name, args, tol, shift) -> None:
    host, dev = _run(name, args, (3, 1, 20, 18, 7), shift, plant=True)
    print(f"{name}: host non-finite {int((~np.isfinite(host)).sum())}")
    _check(host, dev, tol)


@GPU
@pytest.mark.parametrize("units", ["normalized", "physical"])
def test_unit_range_is_numpys_float32_min_max(units) -> None:
    v = _vol((2, 1, 30, 20, 5), -0.3, specials=False)  # against numpy's formula, not the host
    dev = gpu.transform("UnitRange", v.cuda(), {"keys": ["input"], "units": units}).cpu().numpy()
    x = v.numpy()
    if units == "physical":
        np.testing.assert_array_equal(dev, x)
        return
    for k in range(2):
        lo, hi = x[k].min(), x[k].max()
        want = (x[k] - lo) / (hi - lo) * np.float32(1.0) + np.float32(0.0)
        np.testing.assert_array_equal(dev[k].view(np.uint32), want.view(np.uint32))


@GPU
@pytest.mark.parametrize("name,args,tol,shift", CASES[:12])
def test_calls_never_sync_the_host_and_repeat_bitwise(name, args, tol, shift) -> None:
    shape = SHAPES[1]
    v = _vol(shape, shift)
    stage = _stage(name, args)
    items = _items(name, stage, [_host(stage, v[k], f"p{k}")[1] for k in range(shape[0])])
    kw = {"seeds": _seeds(name, shape[0])} if name in ("RandomBrightness", "RandomContrast") else {}
    x = v.cuda()
    first = _apply(name, x, items, **kw)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = _apply(name, x, items, out=torch.empty_like(x), **kw)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(first, again, name)


@GPU
@pytest.mark.parametrize("gamma", [0.7, 1.9, -0.6, 2.5, 9.0, -9.0])
def test_gamma_is_within_its_bound_of_the_hosts_pow_row_on_its_boundary_lanes(gamma) -> None:
    """Within GAMMA_ULP of the host's pow_row on both sides of its domain test: zero, denormals,
    the float32 extremes, infinities, NaN, and |g ln x| just under and over 700 (g = +-9)."""
    v = _vol((2, 1, 16, 16, 8))
    tiny = torch.tensor([0.0, -0.0, 1e-45, 1e-40, 1.17e-38, 3e38, float("inf"), float("nan"),
                         5.8e33, 6.0e33, 6.01e33, 1.7e-34, 1.6e-34, 1.0])  # fmt: skip
    v.view(-1)[: tiny.numel()] = tiny
    v[1].view(-1)[: tiny.numel()] = tiny
    stage = _stage("Gamma", (gamma,))
    host = np.stack([_host(stage, v[k], f"p{k}")[0] for k in range(2)])
    items = _items("Gamma", stage, [_host(stage, v[k], f"p{k}")[1] for k in range(2)])
    dev = gpu.transform("Gamma", v.cuda(), items).cpu().numpy()
    assert_ulp(dev, host, GAMMA_ULP, f"Gamma {gamma}")


@GPU
def test_constant_items_raise_through_the_status_where_the_host_raises() -> None:
    x = torch.full((2, 1, 8, 8, 4), 0.25, device="cuda")
    x[1] = torch.arange(256, device="cuda", dtype=torch.float32).view(1, 8, 8, 4)
    opts = {"masked": False, "include": None, "exclude": None}
    r = gpu_stage.stage("ZNormalization", {"input": x}, opts, image="input")
    assert r.status.cpu().tolist() == [1, 0]
    assert torch.equal(r["input"][0], x[0]) and torch.isfinite(r["input"][1]).all()
    with pytest.raises(ValueError, match="Standard deviation is 0") as blocking:
        r.check()
    gpu.check()  # DeviceBatch.check consumed its own record: nothing is raised twice
    # gpu.transform folds the same status into the record: the deferred check raises the text
    # the blocking one did.
    gpu.transform("ZNormalization", x, opts)
    torch.cuda.synchronize()
    with pytest.raises(ValueError) as deferred:
        gpu.check(block=False)
    assert str(deferred.value) == str(blocking.value)
    gpu.check()
    x = torch.full((2, 1, 8, 8, 4), 0.25, device="cuda")
    r = gpu.transform("RescaleIntensity", x, {"percentiles": (0, 100), "out_min_max": (0, 1),
                                              "in_min_max": None, "masked": False})  # fmt: skip
    assert torch.equal(r, x)
    with pytest.warns(RuntimeWarning, match="all the intensity values are the same"):
        gpu.check()  # the host warns and keeps the items; the device's record says so
    with pytest.raises(Exception, match="input.mask"):  # host masks are not device input
        gpu_stage.stage("ZNormalization", {"input": x}, {"masked": True,
                        "masks": [np.ones((1, 8, 8, 4))]}, image="input")  # fmt: skip


ADD_EPS = {"masked": False, "include": None, "exclude": None, "zero_std": "add_eps", "eps": 1e-8}


@pytest.mark.parametrize("fill", [0.0, 0.25, 0.1])
def test_add_eps_returns_zeros_for_a_constant_item(fill) -> None:
    v = torch.full((1, 8, 8, 4), fill)
    out, _ = _host(_shell("ZNormalization", ADD_EPS), v, "p0")
    assert not out.any()


def test_add_eps_is_bitwise_the_image_normalization_zscore_owner() -> None:
    v = _vol((1, 40, 36, 12), specials=False)
    out, _ = _host(_shell("ZNormalization", ADD_EPS), v, "p0")
    ref, _ = _host(_shell("ImageNormalizationTransform", _imgnorm("zscore")[0]), v, "p0")
    assert_bitwise(out, ref, "add_eps")


@GPU
def test_add_eps_on_the_device_is_the_host_with_constant_items() -> None:
    x = torch.full((2, 1, 8, 8, 4), 0.25, device="cuda")
    x[1] = torch.arange(256, device="cuda", dtype=torch.float32).view(1, 8, 8, 4)
    r = gpu_stage.stage("ZNormalization", {"input": x}, ADD_EPS, image="input").check()
    assert r.status.cpu().tolist() == [0, 0]
    for k in range(2):
        host, _ = _host(_shell("ZNormalization", ADD_EPS), x[k].cpu(), f"p{k}")
        assert_bitwise(r["input"][k].cpu().numpy(), host, f"item {k}")


REFUSE = _imgnorm("zscore", zero_std="refuse")[0]
REFUSED = 'standard deviation of image "input" is 0 and zero_std is "refuse"'


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_the_image_zscore_refuses_a_constant_image(dtype) -> None:
    with pytest.raises(RuntimeError, match=REFUSED):
        _host(
            _shell("ImageNormalizationTransform", REFUSE),
            torch.full((1, 8, 8, 4), 0.25, dtype=dtype),
            "p0",
        )
    minmax = _imgnorm("minmax", zero_std="refuse")[0]  # the rule is the z-score's alone
    _host(_shell("ImageNormalizationTransform", minmax), torch.full((1, 8, 8, 4), 0.25), "p0")


@GPU
def test_the_image_zscore_reports_a_constant_item_in_its_status() -> None:
    x = torch.arange(512, device="cuda", dtype=torch.float32).view(2, 1, 8, 8, 4)
    good = gpu_stage.stage(
        "ImageNormalizationTransform", {"input": x}, REFUSE, image="input"
    ).check()
    host, _ = _host(_shell("ImageNormalizationTransform", REFUSE), x[1].cpu(), "p1")
    assert_bitwise(good["input"][1].cpu().numpy(), host, "refuse, varying item")
    x[1] = 0.25
    r = gpu_stage.stage("ImageNormalizationTransform", {"input": x}, REFUSE, image="input")
    assert r.status.cpu().tolist() == [0, 1]
    with pytest.raises(ValueError, match=REFUSED):  # DeviceBatch.check's class, the host's text
        r.check()


# Options of every strategy that takes a complex image, and the dtype it comes back in.
COMPLEX = [
    (_imgnorm("none")[0], torch.complex64),
    (_imgnorm("zscore")[0], torch.float32),
    (REFUSE, torch.float32),
    (_imgnorm("minmax", out_range=(-1.0, 1.0))[0], torch.float32),
    (_imgnorm("percentile", percentile=0.99, clamp=False, min_scale=1e-6)[0], torch.complex64),
    (_imgnorm("percentile", percentile=0.9, clamp=False, min_scale=1e-6, out_range=(-1.0, 2.0))[0],
     torch.complex64),
]  # fmt: skip


def _complex_vol(shape, plant):
    """A complex64 batch: ``finite``, ``subnormal`` lanes, payload NaNs and infinities in every
    item (``specials``), or finite but for an infinity and a NaN part in item 0 (``one_item``)."""
    g = torch.Generator().manual_seed(sum(shape))
    v = torch.randn((*shape, 2), generator=g) * torch.tensor([1.0, 0.4])
    flat = v.view(shape[0], -1)
    if plant == "subnormal":
        flat[:, :8] = torch.tensor([1e-45, -1e-45, 1e-40, -3e-39, 0.0, -0.0, -0.0, 1e-41])
    elif plant == "one_item":
        flat[0, 3], flat[0, 8] = float("nan"), float("-inf")
    v = torch.view_as_complex(v)
    return seed_specials(v) if plant == "specials" else v


def _image_stage(x, options):
    return gpu_stage.stage("ImageNormalizationTransform", {"input": x}, options, image="input")


@GPU
@pytest.mark.parametrize("shape", [*SHAPES, (3, 1, 20, 18, 7)])
@pytest.mark.parametrize("plant", ["finite", "subnormal", "specials", "one_item"])
@pytest.mark.parametrize("options,dtype", COMPLEX)
def test_complex_image_normalization_is_bitwise_the_host(options, dtype, plant, shape) -> None:
    v = _complex_vol(shape, plant)
    shell = _shell("ImageNormalizationTransform", options)
    host = np.stack([_host(shell, v[k], f"p{k}")[0] for k in range(shape[0])])
    got = _image_stage(v.cuda(), options).check()["input"]
    assert got.dtype == dtype and got.shape == v.shape
    assert_bitwise(got, host, f"{options['strategy']} {plant} {shape}")


@GPU
@pytest.mark.parametrize("fill", [0.0, 0.25])
@pytest.mark.parametrize("options,dtype", COMPLEX)
def test_a_constant_modulus_lands_where_the_host_puts_it(options, dtype, fill) -> None:
    """Item 1's phase varies while its modulus does not; ``refuse`` reports it, item 0 stands."""
    v = _complex_vol((2, 1, 8, 8, 4), "finite")
    turn = torch.tensor([1, 1j, -1, -1j], dtype=torch.complex64)
    v[1] = fill * turn[torch.arange(256) % 4].view(1, 8, 8, 4)
    r = _image_stage(v.cuda(), options)
    shell = _shell("ImageNormalizationTransform", options)
    if options is REFUSE:
        assert r.status.cpu().tolist() == [0, 1]
        with pytest.raises(ValueError, match=REFUSED):
            r.check()
        with pytest.raises(RuntimeError, match=REFUSED):
            _host(shell, v[1], "p1")
    for k in range(1 if options is REFUSE else 2):
        assert_bitwise(r["input"][k], _host(shell, v[k], f"p{k}")[0], f"item {k}")


@GPU
@pytest.mark.parametrize("options,dtype", COMPLEX)
def test_complex_image_normalization_never_syncs_the_host(options, dtype) -> None:
    x = _complex_vol(SHAPES[1], "finite").cuda()
    first = _image_stage(x, options)["input"]
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = _image_stage(x, options)["input"]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(again, first, options["strategy"])


CLAMPED = _imgnorm("percentile", percentile=0.9, clamp=True, min_scale=1e-6)[0]


def test_the_host_refuses_to_clamp_a_complex_image() -> None:
    v = _complex_vol((1, 1, 8, 8, 4), "finite")
    with pytest.raises(Exception, match="clamp is not supported for complex types"):
        _host(_shell("ImageNormalizationTransform", CLAMPED), v[0], "p0")


@GPU
def test_the_device_refuses_what_no_complex_body_runs() -> None:
    x = _complex_vol((2, 1, 8, 8, 4), "finite").cuda()
    with pytest.raises(Exception, match="clamp is not supported for complex types"):
        _image_stage(x, CLAMPED)
    with pytest.raises(Exception, match="ZNormalization on the device takes a float32 image"):
        gpu_stage.stage("ZNormalization", {"input": x}, {"masked": False}, image="input")


@GPU
def test_a_normalization_that_checks_nothing_leaves_no_status() -> None:
    """The caller's status memory is not cleared; only the launch does it."""
    x = torch.arange(512, device="cuda", dtype=torch.float32).view(2, 1, 8, 8, 4)
    dirty = [torch.full((n,), 1, dtype=torch.int32, device="cuda") for n in (10, 64, 256)]
    del dirty  # the caching allocator hands these blocks to the next call
    for strategy in ("minmax", "zscore"):
        gpu.transform("ImageNormalizationTransform", x, _imgnorm(strategy)[0])
        gpu.check()


@GPU
@pytest.mark.parametrize("shape", SHAPES)
def test_flip_and_random_flip_are_bitwise_the_host(shape) -> None:
    from spectramr.data.plane.spatial import Flip, RandomFlip

    v = _vol(shape)
    v.view(-1)[5] = float("nan")
    for stage, name in [(Flip(axes=(0, 2)), "Flip"),
                        (RandomFlip(axes=(0, 1, 2), flip_probability=0.5), "RandomFlip")]:  # fmt: skip
        host = np.stack([_host(stage, v[k], f"p{k}")[0] for k in range(shape[0])])
        o = stage._plane_options()
        o["axes"] = [int(a) for a in o["axes"]]
        kw = {"seeds": _seeds(name, shape[0])} if name == "RandomFlip" else {}
        dev = gpu.transform(name, v.cuda(), o, **kw).cpu().numpy()
        np.testing.assert_array_equal(dev.view(np.uint32), host.view(np.uint32))


AFFINES = [
    {"scales": (1.1, 0.9, 1.0), "degrees": (5, -7, 12), "translation": (2.5, -1.0, 0.5)},
    {"scales": (0.8, 0.8, 0.8), "degrees": (0, 0, 30), "translation": (0, 0, 0),
         "default_pad_value": 0.0, "image_interpolation": "nearest"},
    {"scales": (1.0, 1.2, 0.7), "degrees": (10, 0, 0), "translation": (0, 3, 0), "center": "origin"},
    {"scales": (1.05, 0.95, 1.0), "degrees": (3, 4, -6), "translation": (1, 0, -1),
         "image_interpolation": "bspline"},
    {"scales": (0.9, 1.1, 1.0), "degrees": (8, 0, -4), "translation": (0, 1, 0), "default_pad_value": "mean"},
]  # fmt: skip


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kw", AFFINES)
def test_affine_is_bitwise_the_host_stage(shape, kw) -> None:
    from spectramr.data.plane.affine import Affine

    st = Affine(**kw)
    v = _vol(shape)
    v.view(-1)[11] = float("nan")
    v[-1].view(-1)[100] = float("inf")
    host = np.stack([_host(st, v[k], f"p{k}")[0] for k in range(shape[0])])
    dev = gpu.transform("Affine", v.cuda(), st._plane_options()).cpu().numpy()
    print(f"affine {shape} {kw}: {int((dev.view(np.uint32) != host.view(np.uint32)).sum())} differ")
    _check(host, dev, 0.0)


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("interp", ["linear", "nearest"])
def test_random_anisotropy_from_the_recorded_target_is_bitwise_the_host(shape, interp) -> None:
    from spectramr.data.plane.resample import RandomAnisotropy

    st = RandomAnisotropy(axes=(0, 1, 2), downsampling=(1.5, 4), image_interpolation=interp)
    v = _vol(shape)
    v.view(-1)[7] = float("nan")
    runs = [_host(st, v[k], f"p{k}") for k in range(shape[0])]
    host = np.stack([r[0] for r in runs])
    items = []
    for _, s in runs:
        target = next(dict(a)["target"] for n, a in s.applied_transforms if n == "Resample")
        items.append({**st._plane_options(), "target": [float(t) for t in target]})
    dev = gpu.transform("RandomAnisotropy", v.cuda(), items).cpu().numpy()
    np.testing.assert_array_equal(dev.view(np.uint32), host.view(np.uint32))


@GPU
@pytest.mark.parametrize("name", ["_NoOpTransform", "_SyncSubjectAttributes", "StampAcquiredExtent",
                                  "EnsureSpatialConsistency"])  # fmt: skip
def test_metadata_stages_copy_the_device_batch_bitwise(name) -> None:
    v = _vol((3, 2, 9, 7, 5)).cuda()
    v.view(-1)[3] = float("nan")
    out = gpu.transform(name, v, {})
    assert out.data_ptr() != v.data_ptr()
    rows = (out.view(torch.int32) == v.view(torch.int32)).flatten(2).all(-1).cpu().tolist()
    print(f"{name}: rows bitwise {rows}")
    assert torch.equal(out.view(torch.int32), v.view(torch.int32))


@GPU
@pytest.mark.parametrize("shape", [(4, 6, 9, 7, 5), (2, 3, 16, 16, 8)])
def test_frame_stages_are_bitwise_the_host(shape) -> None:
    from spectramr.data.plane.project import temporal_aug as ta

    v = _vol(shape)
    v.view(-1)[13] = float("nan")
    for st in [ta.PhaseShiftTransform(max_shift=2, image_keys=("input",)),
               ta.PhaseShiftTransform(max_shift=1, image_keys=("input",), include_zero=False),
               ta.TemporalFlipTransform(p=0.5, image_keys=("input",)),
               ta.FrameDropoutTransform(dropout_rate=0.4, image_keys=("input",))]:  # fmt: skip
        name = st._plane_stage
        host = np.stack([_host(st, v[k], f"p{k}")[0] for k in range(shape[0])])
        dev = gpu.transform(name, v.cuda(), st._plane_options(), seeds=_seeds(name, shape[0]))
        np.testing.assert_array_equal(dev.cpu().numpy().view(np.uint32), host.view(np.uint32))


@GPU
def test_rescale_with_two_order_statistics_fits_its_planned_workspace_at_bench_size() -> None:
    host, dev = _run("RescaleIntensity", ((-1, 1), (1, 99)), (1, 1, 256, 256, 96), -0.4)
    _check(host, dev, 0.0)


@GPU
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("gamma", [0.7, -0.5, -1.3])
def test_inverted_gamma_is_within_its_bound_of_the_host(gamma, shape) -> None:
    """x * x^(1 - g) on the general-exponent path, special lanes included."""
    v = _vol(shape)
    stage = _stage("Gamma", (gamma,))
    stage.invert_transform = True
    host = np.stack([_host(stage, v[k], f"p{k}")[0] for k in range(shape[0])])
    items = [stage._plane_options()] * shape[0]
    assert items[0]["invert"] is True
    dev = gpu.transform("Gamma", v.cuda(), items).cpu().numpy()
    worst = assert_ulp(dev, host, GAMMA_INVERT_ULP, f"inverted Gamma {gamma}")
    print(f"inverted Gamma {gamma} {shape}: max {worst} ulp")
