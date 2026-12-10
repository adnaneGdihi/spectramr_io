"""Parity of the native normalizations (``kernels/norm``) with ``data/transforms/normalization.py``.

Tolerances, named per case: the divide, clamp, min-max, percentile and kspace-domain scale paths
are bitwise; z-score is within 8 eps of the output range (float64 mean accumulation against
torch's); the log compression and decompression are within 4 ulp (libm against SLEEF
``log1p``/``expm1``, then a divide and two products); the image-domain scales carry the FFT's 1e-5.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")

GOLD = np.load(Path(__file__).parent / "goldens" / "norm_golden.npz")
CASES = [
    {k.split("_", 1)[1]: GOLD[k] for k in GOLD.files if k.split("_", 1)[0] == str(i)}
    for i in range(len({k.split("_", 1)[0] for k in GOLD.files}))
]
ULP = {
    "kspace_normalize_into": 4,
    "kspace_denormalize_into": 4,
    "unary_into": 1,
    "decompress_magnitude": 1,
}


def _real(a):
    return a.view(a.real.dtype) if np.iscomplexobj(a) else a


def _id(c):
    kw = json.loads(str(c["kw"]))
    return f"{c['op']}-{c['x'].dtype}-{'-'.join(f'{k}={v}' for k, v in kw.items() if k != 'pairs')}"


def _call(c):
    op, x, kw = str(c["op"]), np.ascontiguousarray(c["x"]), json.loads(str(c["kw"]))
    for k in ("pairs", "out_range"):
        if kw.get(k) is not None:
            kw[k] = tuple(kw[k])
    if op == "kspace_scale":
        return native.kspace_scale(x, **kw), None
    out = np.empty_like(x)
    if op == "decompress_magnitude":
        native.unary_into(x, out, "clamp", b=30.0)
        native.unary_into(out.copy(), out, "expm1")
        return (), out
    if op == "unary_into":
        native.unary_into(x, out, kw.pop("op"), **kw)
        return (), out
    return getattr(native, op)(x, out, **kw), out


@pytest.mark.parametrize("c", CASES, ids=_id)
def test_native_normalization_matches_the_owner(c, torch213_rank_rule):
    got, out = _call(c)
    op = str(c["op"])
    stat = np.asarray(got if isinstance(got, tuple) else [got], np.float64)[: c["stat"].size]
    if op == "kspace_scale":
        domain = json.loads(str(c["kw"]))["domain"]
        rtol = 0 if domain == "kspace" else 1e-5
        np.testing.assert_allclose(stat, c["stat"], rtol=rtol)
        return
    if op == "minmax_into" and not got[2]:
        np.testing.assert_array_equal(out, c["x"])
        return
    if op == "zscore_into":
        eps = np.finfo(c["x"].dtype).eps
        np.testing.assert_allclose(out, c["out"], rtol=0, atol=8 * eps * np.abs(c["out"]).max())
        np.testing.assert_allclose(stat, c["stat"], rtol=4 * eps)
        return
    if op in ULP and json.loads(str(c["kw"])).get("log_scaling", "kspace" not in op):
        np.testing.assert_array_max_ulp(_real(out), _real(c["out"]), maxulp=ULP[op])
        return
    np.testing.assert_array_equal(out, c["out"])
    if got is not None:  # the inverses take the scale and return nothing
        dt = c["x"].real.dtype
        np.testing.assert_array_equal(stat.astype(dt), c["stat"].astype(dt))


def test_zscore_without_eps_refuses_constant_input_and_leaves_out_untouched():
    x, out = np.full(64, 3.0, np.float32), np.full(64, -7.0, np.float32)
    assert native.zscore_into(x, out) is None
    assert (out == -7.0).all()


def test_results_do_not_depend_on_the_thread_count():
    x = np.random.default_rng(0).standard_normal((16, 320, 320)).astype(np.float32)
    a, b = np.empty_like(x), np.empty_like(x)
    assert native.percentile_into(x, a, threads=1) == native.percentile_into(x, b, threads=4)
    np.testing.assert_array_equal(a, b)


def test_refusals_raise():
    x = np.ones(8, np.float32)
    with pytest.raises((TypeError, ValueError)):
        native.zscore_into(x, x)
    with pytest.raises(ValueError, match="unknown scale domain"):
        native.kspace_scale(np.ones((1, 1, 4, 4), np.complex64), "bogus")
    with pytest.raises(ValueError, match="center_fraction"):
        native.kspace_scale(np.ones((1, 1, 4, 4), np.complex64), "acs")
    z = np.ones(8, np.complex64)
    with pytest.raises(NotImplementedError):
        native.percentile_into(z, np.empty_like(z))
    with pytest.raises(ValueError):
        native.kspace_normalize_into(np.ones(9, np.float32), np.empty(9, np.float32), pairs=(1, 4))


def test_call_releases_the_gil():
    x = np.random.default_rng(1).standard_normal((64, 512, 512)).astype(np.float32)
    out, ticks, done = np.empty_like(x), [], threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(1)

    t = threading.Thread(target=tick)
    t.start()
    native.zscore_into(x, out, eps=1e-8, threads=1)
    done.set()
    t.join()
    assert len(ticks) > 10


@pytest.mark.parametrize("pe", [0, 1, -3])
def test_the_acs_scale_refuses_a_phase_encode_axis_other_than_minus_one_or_two(pe):
    x = np.ones((1, 1, 8, 8), np.complex64)
    with pytest.raises(ValueError, match="must be -1 or -2"):
        native.kspace_scale(x, "acs", center_fraction=0.5, phase_encode_axis=pe)
