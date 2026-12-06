"""`cast_output` against the owner's `WriterService.cast`: bitwise, layout included, for every
source dtype numpy saves into every `OUTPUT_DTYPES` target, and the refusals: a NaN bound for an
integer target raises where the owner writes numpy's undefined 0 (owner ruling 2026-12-05)."""

import re
import warnings

import numpy as np
import pytest
from spectramr.data.writers.service import OUTPUT_DTYPES, WriterService

native = pytest.importorskip("spectramr_native")
TARGETS = sorted(OUTPUT_DTYPES)
SOURCES = ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8"]


def owner(a, t):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WriterService.cast(a, t)


def values(dtype, n=4096, seed=0):
    r = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt.kind == "f":
        edges = [
            0.5,
            1.5,
            2.5,
            -0.5,
            -2.5,
            32767.4,
            32767.5,
            -32768.6,
            65535.5,
            7e4,
            -7e4,
            np.inf,
            -np.inf,
            1 + 2**-11 + 2**-40,
            65519.0,
            65520.0,
            1e-8,
            -0.0,
        ]
        x = np.concatenate([r.standard_normal(n) * 10.0 ** r.integers(-6, 6, n), edges])
        return x.astype(dt)
    if dt.kind == "b":
        return r.integers(0, 2, n).astype(bool)
    info = np.iinfo(dt)
    return r.integers(info.min, info.max, n, dtype=dt, endpoint=True)


def layouts(a):
    m = a[: a.size // 12 * 12].reshape(3, 4, -1)
    return {
        "c": m,
        "f": np.asfortranarray(m),
        "strided": m[:, ::2, ::3],
        "reversed": m[::-1, :, ::-2],
        "transposed": m.transpose(2, 0, 1),
        "zero_d": m[0, 0, 0, ...],
        "empty": m[:, :0],
        "big": m.astype(m.dtype.newbyteorder(">")),
        "unaligned": np.frombuffer(b"\0" + m.tobytes(), m.dtype, offset=1).reshape(m.shape),
    }


def assert_same(got, want):
    assert got.dtype == want.dtype and got.shape == want.shape
    assert got.strides == want.strides, (got.strides, want.strides)
    assert got.tobytes("A") == want.tobytes("A")


def safe_for(owner_dtype, src):
    """Whether numpy's own result is defined: no NaN, no float16 bound past the range."""
    if not np.issubdtype(np.dtype(owner_dtype), np.integer) or src.dtype.kind != "f":
        return src
    keep = ~np.isnan(src)
    if src.dtype == np.float16:
        keep &= (
            np.abs(src.astype(np.float64)) < 32767.5 if owner_dtype == "int16" else ~np.isinf(src)
        )
    return np.where(keep, src, 0).astype(src.dtype)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("src", SOURCES)
def test_every_source_and_layout_matches_the_owner_bitwise(src, target):
    base = safe_for(target, values(src))
    for a in layouts(base).values():
        try:
            want = owner(a, target)
        except OverflowError as e:
            with pytest.raises(OverflowError, match=f"^{re.escape(str(e))}$"):
                native.cast_output(a, target, nan="raise")
            continue
        got = native.cast_output(a, target, nan="raise")
        if want is a:  # astype(copy=False): the owner hands the input back; the service does too
            assert got.dtype == a.dtype and got.tobytes() == a.tobytes()
        else:
            assert_same(got, want)


@pytest.mark.parametrize("target", ["int16", "uint16"])
@pytest.mark.parametrize("src", ["f2", "f4", "f8"])
def test_nan_raises_where_the_owner_writes_zero(src, target):
    a = np.array([1.5, np.nan, -2.5], src)
    with pytest.raises(ValueError, match=f"^NaN has no {target} value"):
        native.cast_output(a, target, nan="raise")
    assert owner(a, target)[1] == 0


def test_float_targets_keep_nan_bits_as_numpy():
    bits = np.array([0x7FF8000000000000, 0x7FF0000000000001, 0xFFF4000000000000], np.uint64)
    for a in (bits.view(np.float64), bits.view(np.float64).astype(np.float32)):
        for t in ("float16", "float32"):
            assert_same(native.cast_output(a, t), owner(a, t))


@pytest.mark.parametrize(("target", "value"), [("int16", 32768.0), ("uint16", np.inf)])
def test_a_float16_bound_past_the_range_raises_where_the_owner_wraps(target, value):
    a = np.array([value, 3], np.float16)
    with pytest.raises(ValueError, match="float16"):
        native.cast_output(a, target, nan="raise")
    assert owner(a, target)[0] in (-32768, 0)  # numpy's undefined conversion on this CPU


def test_refusals_match_the_owner():
    for bad in (np.zeros(2, np.complex64), np.zeros(2, np.complex128)):
        with pytest.raises(ValueError) as want:
            owner(bad, "int16")
        with pytest.raises(ValueError, match=f"^{re.escape(str(want.value))}$"):
            native.cast_output(bad, "int16")
    for bad in ("int32", "float64"):  # one refusal, in Rust, with the owner's message
        with pytest.raises(ValueError) as want:
            owner(np.zeros(2), bad)
        with pytest.raises(ValueError, match=f"^{re.escape(str(want.value))}$"):
            native.cast_output(np.zeros(2, bad), bad)
    with pytest.raises(ValueError, match=r"writer\.cast_nan \"zero\" is not served"):
        native.cast_output(np.zeros(2), "int16", nan="zero")


def test_only_a_same_dtype_float_cast_hands_the_input_back():
    a = np.zeros(3, np.float32)
    assert native.cast_output(a, "float32") is a
    assert native.cast_output(a, "float32", scale=1.0) is not a
    assert native.cast_output(a.astype(">f4"), "float32").dtype == np.dtype("<f4")
    b = np.zeros(3, np.int16)
    assert native.cast_output(b, "int16") is not b  # the owner's clip(...).astype copies too
