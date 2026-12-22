"""The CUDA `Crop` / `Pad` / `CropOrPad` stages: one gather per key, bitwise the host stage.

Every image entry on the batch's grid is rewritten, as the host rewrites every selected image;
NaN and infinities planted in the input must land where the host puts them (a maximum/minimum
fill of an item holding a NaN is NaN on both sides).
"""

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
ROOT = 13
SHAPE = (3, 2, 21, 16, 9)

CASES = [
    ("crop", lambda: T.Crop((2, 3, 0, 4, 1, 1))),
    ("pad0", lambda: T.Pad((2, 1, 3, 0, 1, 2))),
    ("pad_num", lambda: T.Pad((1, 1, 1, 1, 1, 1), padding_mode=-2.5)),
    ("pad_edge", lambda: T.Pad((3, 2, 0, 1, 2, 0), padding_mode="edge")),
    ("pad_reflect", lambda: T.Pad((3, 2, 4, 1, 2, 3), padding_mode="reflect")),
    ("pad_symmetric", lambda: T.Pad((3, 2, 4, 1, 2, 3), padding_mode="symmetric")),
    ("pad_wrap", lambda: T.Pad((25, 2, 4, 1, 2, 3), padding_mode="wrap")),
    ("pad_max", lambda: T.Pad((1, 2, 0, 1, 2, 0), padding_mode="maximum")),
    ("pad_min", lambda: T.Pad((1, 2, 0, 1, 2, 0), padding_mode="minimum")),
    ("cop_mixed", lambda: T.CropOrPad((16, 20, 8))),
    ("cop_reflect", lambda: T.CropOrPad((30, 9, 12), padding_mode="reflect")),
    ("cop_only_crop", lambda: T.CropOrPad((16, 20, 8), only_crop=True)),
    ("cop_only_pad", lambda: T.CropOrPad((16, 20, 8), only_pad=True)),
    ("cop_random", lambda: T.CropOrPad((12, 10, 5), location="random")),
]


def _batch(plant):
    g = torch.Generator().manual_seed(7)
    x = seed_specials(torch.rand(SHAPE, generator=g) + 0.05)
    m = (torch.rand((SHAPE[0], 1, *SHAPE[2:]), generator=g) > 0.5).to(torch.uint8)
    if plant:
        x.view(-1)[5] = float("nan")
        x[1].view(-1)[40] = float("inf")
        x[2].view(-1)[-3] = float("-inf")
    return x, m


def _host(stage, x, m, k):
    images = {"input": T.ScalarImage(tensor=x[k].clone())}
    if m is not None:
        images["mask"] = T.LabelMap(tensor=m[k].clone())
    with T.draw_scope(f"p{k}", pass_index=0, seed=ROOT):
        s = stage(T.Subject(**images, file_id=f"p{k}"))
    return [s[key].data for key in images]


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int32) if t.dtype == torch.float32 else t


@GPU
@pytest.mark.parametrize("plant", [False, True])
@pytest.mark.parametrize("case,make", CASES)
def test_device_crop_pad_is_bitwise_the_host(case, make, plant) -> None:
    stage = make()
    x, m = _batch(plant)
    seeds = [nat.plane_draw_seed(ROOT, 0, f"p{k}", "CropOrPad", "0") for k in range(SHAPE[0])]
    kw = {"seeds": seeds} if "random" in case else {}

    def device():
        return gpu_stage.stage(
            stage._plane_stage,
            {"input": x.cuda()} | ({} if m is None else {"mask": m.cuda()}),
            stage._plane_options(),
            image="input",
            **kw,
        )

    try:
        host = [_host(stage, x, m, k) for k in range(SHAPE[0])]
    except ValueError as exc:  # a fill the uint8 mask cannot hold: the device raises the same
        with pytest.raises(ValueError, match=str(exc).replace(".", r"\.")):
            device()
        return
    r = device()
    for j, key in enumerate(("input",) if m is None else ("input", "mask")):
        want = torch.stack([h[j] for h in host])
        got = r[key].cpu()
        assert (got.shape, got.dtype) == (want.shape, want.dtype), (key, got.shape, want.shape)
        assert_bitwise(got, want, key)


@GPU
@pytest.mark.parametrize("mode", ["maximum", "minimum"])
def test_a_uint16_statistic_fill_is_bitwise_the_host(mode) -> None:
    x, _ = _batch(False)
    g = torch.Generator().manual_seed(11)
    # Values on both sides of 32768, so a signed ordering would pick another extreme.
    m = torch.randint(0, 65536, (SHAPE[0], 1, *SHAPE[2:]), generator=g).to(torch.uint16)
    stage = T.Pad((1, 1, 0, 0, 0, 0), padding_mode=mode)
    r = gpu_stage.stage("Pad", {"input": x.cuda(), "mask": m.cuda()}, stage._plane_options(),
                        image="input")  # fmt: skip
    want = torch.stack([_host(stage, x, m, k)[1] for k in range(SHAPE[0])])
    got = r["mask"].cpu()
    assert got.dtype == want.dtype == torch.uint16
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@GPU
def test_items_reaching_different_shapes_refuse_by_name() -> None:
    x, _ = _batch(False)
    with pytest.raises(Exception, match="one device batch has one shape"):
        gpu_stage.stage(
            "Pad", {"input": x.cuda()},
            [{"bounds": (1, 1, 1, 1, 1, 1), "padding_mode": 0},
             {"bounds": (0, 0, 1, 1, 1, 1), "padding_mode": 0},
             {"bounds": (1, 1, 1, 1, 1, 1), "padding_mode": 0}],
            image="input",
        )  # fmt: skip


@GPU
def test_items_selecting_different_images_refuse_by_name() -> None:
    x, _ = _batch(False)
    item = {"bounds": (1, 1, 1, 1, 1, 1), "padding_mode": 0}
    with pytest.raises(Exception, match="share include/exclude"):
        gpu_stage.stage("Pad", {"input": x.cuda()},
                        [item, {**item, "exclude": ["input"]}, item], image="input")  # fmt: skip


@GPU
def test_crop_pad_calls_never_sync_the_host() -> None:
    x, _ = _batch(False)
    batch = {"input": x.cuda()}
    opts = T.CropOrPad((16, 20, 8), padding_mode="maximum")._plane_options()
    first = gpu_stage.stage("CropOrPad", batch, opts, image="input")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        again = gpu_stage.stage("CropOrPad", batch, opts, image="input")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(first["input"], again["input"], "repeat")


def _subjects(x, m, affines):
    return [T.Subject(input=T.ScalarImage(tensor=x[k].clone(), affine=affines[0](k)),
                      mask=T.LabelMap(tensor=m[k].clone(), affine=affines[1](k)),
                      file_id=f"p{k}")
            for k in range(SHAPE[0])]  # fmt: skip


def _oblique(k):
    import numpy as np

    a = np.array([[0.9, 0.1, 0.0, -3.3], [0.05, 1.7, 0.2, 7.1], [0.0, -0.3, 2.5, 1e-9],
                  [0, 0, 0, 1]])  # fmt: skip
    a[:3, 3] += 0.37 * k
    return a


# A negative pad constant does not fit the uint8 mask: the host refuses it before moving an affine.
MOVING = [c for c in CASES if c[0] != "pad_num"]


@GPU
@pytest.mark.parametrize(("label", "make"), MOVING, ids=[c[0] for c in MOVING])
def test_image_dicts_move_their_affines_as_the_host_does(label, make) -> None:
    x, m = _batch(False)
    host = []
    for s in _subjects(x, m, (_oblique, _oblique)):
        with T.draw_scope(s["file_id"], pass_index=0, seed=ROOT):
            host.append(make()(s))
    want = nat.plane_collate(host)
    given = nat.plane_collate(_subjects(x, m, (_oblique, _oblique)))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    seeds = [nat.plane_draw_seed(ROOT, 0, f"p{k}", type(make()).__name__, "0")
             for k in range(SHAPE[0])]  # fmt: skip
    dev = gpu_stage.stage(type(make()).__name__, batch, make()._plane_options(), image="input",
                          seeds=seeds).check()  # fmt: skip
    for key in ("input", "mask"):
        d, w = dev[key]["affine"], torch.as_tensor(want[key]["affine"])
        assert torch.equal(torch.as_tensor(d).cpu().view(torch.int64), w.view(torch.int64)), key
        assert_bitwise(dev[key]["data"], want[key]["data"], key)


@GPU
def test_crop_or_pad_refuses_images_in_different_spaces_with_the_hosts_text() -> None:
    import numpy as np

    x, m = _batch(False)
    shifted = (_oblique, lambda k: _oblique(k) + np.diag([0, 0, 0.5, 0]))
    with pytest.raises(RuntimeError) as host:
        T.CropOrPad((16, 20, 8))(_subjects(x, m, shifted)[0])
    given = nat.plane_collate(_subjects(x, m, shifted))
    batch = {k: ({**v, "data": v["data"].cuda()} if isinstance(v, dict) else v)
             for k, v in given.items()}  # fmt: skip
    with pytest.raises(RuntimeError) as dev:
        gpu_stage.stage("CropOrPad", batch, T.CropOrPad((16, 20, 8))._plane_options(),
                        image="input")  # fmt: skip
    assert str(dev.value) == str(host.value)
