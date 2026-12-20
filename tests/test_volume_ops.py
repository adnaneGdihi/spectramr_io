"""Crop, pad, flip, crop-or-pad, permute, stack and layouts against the Python owners, bitwise.

Goldens: ``goldens/gen_volume_goldens.py`` (``patching.pad_image``/``crop_image``, ``Flip``,
``CropOrPad``, ``torch.permute``/``stack``, ``transforms.layout``, ``volumes.types``,
``encodings._to_channels_first``). Every comparison is bit for bit; a NaN fill (``maximum`` of
an image holding NaN) is compared as NaN.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

GOLDENS = Path(__file__).parent / "goldens"


def _cases(kind):
    with np.load(GOLDENS / ("volume_pad.npz" if kind == "pad" else "volume_ops.npz")) as z:
        groups = defaultdict(dict)
        for k in z.files:
            g, i, name = k.split("/")
            if g == kind:
                groups[int(i)][name] = z[k]
    return [groups[i] for i in sorted(groups)]


def _same(got, want):
    assert got.dtype == want.dtype and got.shape == want.shape
    if got.dtype.kind in "fc":
        nan = np.isnan(want)
        assert np.array_equal(np.isnan(got), nan)
        got, want = got[~nan], want[~nan]
    assert got.tobytes() == want.tobytes()


def _mode(c):
    return float(c["mode"]) if bool(c["numeric"]) else str(c["mode"])


def _affine_after(affine, padding=None, cropping=None):
    """The affine after a CropOrPad plan: the pad's origin shift (``-pad_ini``), then the crop's."""
    a = np.ascontiguousarray(affine, dtype=np.float64)
    if padding is not None:
        a = native.plane_affine_shift(a, [-int(padding[k]) for k in (0, 2, 4)])
    if cropping is not None:
        a = native.plane_affine_shift(a, [int(cropping[k]) for k in (0, 2, 4)])
    return a


def _plan(shape, target, only_crop=False, only_pad=False):
    target = [float(t) for t in target]
    return native.plane_crop_or_pad_plan(
        tuple(shape), target, "voxels", (1.0, 1.0, 1.0), only_crop, only_pad
    )


def _widths(w):
    return [(0, 0), (int(w[0]), int(w[1])), (int(w[2]), int(w[3])), (int(w[4]), int(w[5]))]


def test_pad_matches_pad_image_in_every_mode_and_dtype():
    n = 0
    for c in _cases("pad"):
        x = c["x"]
        for k, w in enumerate(c["widths"]):
            _same(_affine_after(c["affine"], padding=[int(v) for v in w]), c["affine_out"][k])
            for m, (name, numeric) in enumerate(zip(c["modes"], c["numeric"], strict=True)):
                mode = float(name) if numeric else str(name)
                want = c[f"out{k}"][m]
                out = np.empty_like(want)
                info = np.iinfo(x.dtype) if x.dtype.kind in "iu" else None
                if info and numeric and not info.min <= np.trunc(mode) <= info.max:
                    # numpy's cast of an out-of-range float is undefined; the plane refuses it.
                    with pytest.raises(ValueError, match="does not fit"):
                        native.pad_into(x, out, _widths(w), mode)
                    continue
                native.pad_into(x, out, _widths(w), mode)
                _same(out, want)
                n += 1
    assert n > 700


def test_crop_and_flip_match_the_owner():
    for c in _cases("crop"):
        ini = [int(v) for v in c["ini"]]
        out = np.empty_like(c["out"])
        native.crop_into(c["x"], out, [0, *ini])
        _same(out, c["out"])
        crop6 = [ini[0], 0, ini[1], 0, ini[2], 0]
        _same(_affine_after(c["affine"], cropping=crop6), c["affine_out"])
    for c in _cases("flip"):
        out = np.empty_like(c["out"])
        native.flip_into(c["x"], out, [int(a) + 1 for a in c["axes"]])
        _same(out, c["out"])


def _six(v):
    return None if v.size == 0 else tuple(int(a) for a in v)


def test_crop_or_pad_plan_output_and_affine_match_the_transform():
    for c in _cases("cop"):
        oc, op = bool(c["only_crop"]), bool(c["only_pad"])
        pad, crop = _six(c["padding"]), _six(c["cropping"])
        want_plan = (None if oc else pad, None if op else crop)
        plan = _plan(c["x"].shape[1:], c["target"], oc, op)
        assert plan == want_plan
        out = np.empty_like(c["out"])
        native.crop_or_pad_into(c["x"], out, *plan, _mode(c))
        _same(out, c["out"])
        _same(_affine_after(c["affine"], *plan), c["affine_out"])


def test_random_location_reproduces_the_drawn_placement():
    for c in _cases("cop_random"):
        crop = _six(c["cropping"])
        out = np.empty_like(c["out"])
        native.crop_or_pad_into(c["x"], out, None, crop, 0.0)
        _same(out, c["out"])


def test_permute_stack_and_layouts_match_torch_and_the_layout_owners():
    for c in _cases("perm"):
        out = np.empty_like(c["out"])
        native.permute_into(c["x"], out, [int(p) for p in c["perm"]])
        _same(out, c["out"])
    for c in _cases("stack"):
        out = np.empty_like(c["out"])
        native.stack_into(list(c["xs"]), out)
        _same(out, c["out"])
    for c in _cases("layout"):
        pe = str(c["pe"])
        canon = np.empty_like(c["canon"])
        native.layout_into(c["x"], canon, "tio", "canonical", pe)
        _same(canon, c["canon"])
        back = np.empty_like(c["back"])
        native.layout_into(canon, back, "canonical", "tio", pe)
        _same(back, c["x"])
    for c in _cases("stacked"):
        out = np.empty_like(c["stacked"])
        native.complex_to_channel_stacked_into(c["z"], out, int(c["dim"]))
        _same(out, c["stacked"])
    for c in _cases("unstacked"):
        out = np.empty_like(c["z"])
        native.channel_stacked_to_complex_into(c["x"], out)
        _same(out, c["z"])
    for c in _cases("chfirst"):
        out = np.empty_like(c["out"])
        native.channels_first_into(c["x"], out)
        _same(out, c["out"])


def test_the_binding_refuses_bad_calls():
    x = np.arange(2 * 4 * 3 * 2, dtype=np.float32).reshape(2, 4, 3, 2)
    with pytest.raises(ValueError, match="overlap"):
        native.flip_into(x, x, [1])
    with pytest.raises(ValueError, match="C-contiguous"):
        native.flip_into(np.asfortranarray(x), np.empty_like(x), [1])
    with pytest.raises(TypeError):
        native.flip_into(x, np.empty(x.shape, np.float64), [1])
    with pytest.raises(IndexError):  # the window runs past the input
        native.crop_into(x, np.empty((2, 5, 3, 2), np.float32), [0, 0, 0, 0])
    with pytest.raises(ValueError):
        native.crop_into(x, np.empty((2, 4, 3), np.float32), [0, 0, 0, 0])
    with pytest.raises(IndexError):
        native.crop_into(x, np.empty((2, 2, 3, 2), np.float32), [0, 3, 0, 0])
    empty = np.empty((1, 0, 3, 1), np.float32)
    with pytest.raises(ValueError, match="empty axis"):
        native.pad_into(
            empty, np.empty((1, 2, 3, 1), np.float32), [(0, 0), (1, 1), (0, 0), (0, 0)], "reflect"
        )
    for mode, exc in (
        ("linear_ramp", NotImplementedError),
        ("bogus", KeyError),
        (np.mean, NotImplementedError),
    ):
        with pytest.raises(exc):
            native.pad_into(
                x, np.empty((2, 6, 3, 2), np.float32), [(0, 0), (1, 1), (0, 0), (0, 0)], mode
            )
    with pytest.raises(ValueError):
        native.stack_into([x, x[:1]], np.empty((2, *x.shape), np.float32))
    buf = np.empty((2, *x.shape), np.float32)
    with pytest.raises(ValueError, match="overlap"):
        native.stack_into([buf[0], x], buf)  # an input inside the destination
    xi, yi = x.astype(np.int64), np.empty(x.shape, np.int64)
    native.flip_into(xi, yi, [1])  # int64 is a plane dtype
    np.testing.assert_array_equal(yi, np.flip(xi, 1))
