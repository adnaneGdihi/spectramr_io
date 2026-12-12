"""The CUDA `Resample` body, launched directly while unregistered (`_piece=True`, parity builds):
data, type and affine of every image bitwise the host stage's, over targets, dtypes, kinds and
interpolations."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
T = pytest.importorskip("spectramr.data.plane")
from _device_parity import assert_bitwise, assert_close, assert_nan_bytes, seed_specials  # noqa: E402, F401

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 3


def _affine(k):
    """One spacing for every item (a device batch has one output shape), origins apart."""
    a = np.diag([0.9, 1.35, 2.0, 1.0])
    a[:3, 3] = [k, 2.0, -1.0]
    return a


def _subjects(dtype, shape=(9, 7, 5), same=False):
    g = torch.Generator().manual_seed(3)
    out = []
    for k in range(B):
        x = (torch.rand((1, *shape), generator=g) * 50 - 10).to(dtype)
        if x.is_floating_point():
            seed_specials(x)
        s = torch.randint(0, 5, (1, *shape), generator=g).to(dtype)
        ref = torch.rand((1, 4, 6, 3), generator=g)
        if same:
            out.append(T.Subject(t1=T.ScalarImage(tensor=x, affine=_affine(k)),
                                 seg=T.LabelMap(tensor=s, affine=_affine(k)), file_id=f"f{k}"))
            continue
        out.append(T.Subject(t1=T.ScalarImage(tensor=x, affine=_affine(k)),
                             seg=T.LabelMap(tensor=s, affine=_affine(k)),
                             ref=T.ScalarImage(tensor=ref, affine=np.diag([2.0, 1.2, 1.5, 1.0])),
                             file_id=f"f{k}"))  # fmt: skip
    return out


def _run(stage, dtype, shape=(9, 7, 5), name="Resample", same=False):
    import warnings

    with warnings.catch_warnings(record=True) as host_warned:
        warnings.simplefilter("always")
        want = nat.plane_collate([stage(s) for s in _subjects(dtype, shape, same)])
    given = nat.plane_collate(_subjects(dtype, shape, same))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    with warnings.catch_warnings(record=True) as dev_warned:
        warnings.simplefilter("always")
        dev = gpu_stage.stage(name, batch, stage._plane_options(), image="t1", _piece=True)
    shown = [[(w.category, str(w.message)) for w in r] for r in (dev_warned, host_warned)]
    assert shown[0] == shown[1]
    for key in ("t1", "seg") if same else ("t1", "seg", "ref"):
        d, w = dev[key], want[key]
        assert d["type"] == w["type"], key
        dd, wd = d["data"], w["data"]
        assert (tuple(dd.shape), dd.dtype) == (tuple(wd.shape), wd.dtype), key
        assert_bitwise(d["data"], w["data"], key)
        a = d["affine"].cpu().numpy() if torch.is_tensor(d["affine"]) else np.asarray(d["affine"])
        assert np.array_equal(a.view(np.int64), np.asarray(w["affine"]).view(np.int64)), key
    return len(shown[1])


DTYPES = [torch.float32, torch.float64, torch.int8, torch.uint8, torch.int16, torch.int32,
          torch.int64]  # fmt: skip


@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("interp", ["nearest", "linear"])
@pytest.mark.parametrize("target", [1.5, (0.7, 1.3, 2.5), "ref"])
def test_resample_is_the_hosts(dtype, interp, target) -> None:
    _run(T.Resample(target, image_interpolation=interp), dtype)


@GPU
def test_a_grid_target_and_scalars_only() -> None:
    grid = ((5, 6, 4), np.diag([1.7, 1.1, 2.2, 1.0]))
    _run(T.Resample(grid, image_interpolation="linear"), torch.float32)
    _run(T.Resample(1.25, scalars_only=True), torch.int16)


@GPU
def test_include_exclude_and_a_flat_axis() -> None:
    _run(T.Resample(1.5, include=["seg"]), torch.float32)
    _run(T.Resample(1.5, exclude=["seg"]), torch.float32)
    _run(T.Resample((1.0, 0.8, 1.0)), torch.float32, shape=(9, 7, 1))


@GPU
def test_the_host_refusals_raise_the_hosts_text() -> None:
    subs = _subjects(torch.float16)
    with pytest.raises(TypeError) as host:
        T.Resample(1.5)(subs[0])
    given = nat.plane_collate(_subjects(torch.float16))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    with pytest.raises(TypeError) as dev:
        gpu_stage.stage("Resample", batch, T.Resample(1.5)._plane_options(), image="t1",
                        _piece=True)  # fmt: skip
    assert str(dev.value) == str(host.value)


RESIZE = [(4, 6, 3), (13, 7, 2), (5, 11, 5), (-1, 3, 9), (7, 7, 7), (9, 7, 5)]


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.uint8])
@pytest.mark.parametrize("interp", ["nearest", "linear"])
def test_resize_is_the_hosts_and_its_fix_up_warns_as_the_host_does(dtype, interp) -> None:
    warned = 0
    for t in RESIZE:
        stage = T.Resize(t, image_interpolation=interp)
        warned += _run(stage, dtype, name="Resize", same=True)
    assert warned > 0, "no target exercised the CropOrPad fix-up"



@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("target", [2.5, (0.7, 2.2, 4.0), "ref"])
def test_antialiased_resample_is_the_hosts(dtype, target) -> None:
    """ITK's recursive Gaussian per line in float64 stored as float32, then the float32 resample:
    bitwise, including an axis that does not shrink (sigma 1e-9)."""
    # Without the shared 4x6x3 reference unless it is the target: ITK refuses its short axis.
    stage = T.Resample(target, image_interpolation="linear", antialias=True)
    _run(stage, dtype, (12, 10, 8), same=target != "ref")


@GPU
def test_antialias_refuses_a_short_axis_with_itks_text() -> None:
    stage = T.Resample(2.0, antialias=True)
    with pytest.raises(RuntimeError) as host:
        stage(_subjects(torch.float32, (9, 7, 3))[0])
    given = nat.plane_collate(_subjects(torch.float32, (9, 7, 3)))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    with pytest.raises(RuntimeError) as dev:
        gpu_stage.stage("Resample", batch, stage._plane_options(), image="t1", _piece=True)
    assert str(dev.value) == str(host.value)


@GPU
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("target", [1.5, (0.7, 1.3, 2.5), "ref"])
def test_bspline_resample_is_the_hosts(dtype, target) -> None:
    """The prefilter (gain, mirror-sum or truncated causal start, both recursions) and the
    64-term sum in the host's float64 order, cast by the host's from_interp: bitwise."""
    _run(T.Resample(target, image_interpolation="bspline", label_interpolation="bspline"), dtype)


@GPU
def test_bspline_after_antialias_and_on_a_flat_axis() -> None:
    _run(T.Resample(2.5, image_interpolation="bspline", antialias=True), torch.int16, (12, 10, 8),
         same=True)
    _run(T.Resample((1.0, 0.8, 1.0), image_interpolation="bspline"), torch.float32, (9, 7, 1))
