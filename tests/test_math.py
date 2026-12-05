"""Elementwise ops, reductions and RSS against torch 2.13 CPU, with measured, asserted bounds.

Goldens: ``goldens/gen_math_goldens.py`` (inputs rebuilt here from its integer LCG). Bitwise
where torch performs the same IEEE operations; within 1 ulp where torch uses a SLEEF vector
routine (``exp``, ``log1p``, ``expm1``, ``pow``, and ``sqrt``, which on AVX-512 is not correctly
rounded in torch); reductions within a relative bound of torch and of the exact sum.
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "goldens"))
from gen_math_goldens import SIZES, UNARY_N, complex_inputs, inputs, reduction_input  # noqa: E402

BITWISE = {"abs", "sign", "scale_offset", "clamp", "nan_to_num"}
BITWISE_POW = {2.0, 3.0, -0.5, -1.0, -2.0}


@pytest.fixture(scope="module")
def g():
    with np.load(HERE / "goldens" / "math_ops.npz") as z:
        return {k: z[k] for k in z.files}


def ulps(a, b):
    """Distance in units in the last place; NaN against NaN is 0, NaN against a number is huge."""
    it = np.int32 if a.dtype == np.float32 else np.int64
    ia, ib = (v.view(it).astype(object) for v in (a, b))
    top = 1 << (8 * a.itemsize - 1)
    order = np.frompyfunc(lambda i: i if i >= 0 else -(i + top), 1, 1)
    d = np.abs(order(ia) - order(ib)).astype(np.float64)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    d[nan_a & nan_b] = 0
    d[nan_a ^ nan_b] = np.inf
    return d


def _args(parts):
    vals = [None if p == "None" else float(p) for p in parts]
    return vals + [None] * (3 - len(vals))


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_unary_ops_match_torch(g, dt):
    x = inputs(UNARY_N[dt], dt)
    for key in [k for k in g if k.startswith(f"unary/{dt}/")]:
        op, *rest = key.split("/")[2:]
        out = np.empty_like(x)
        native.unary_into(x, out, op, *_args(rest))
        d = ulps(out, g[key])
        exact = op in BITWISE or (op == "pow" and float(rest[0]) in BITWISE_POW)
        assert d.max() <= (0 if exact else 1), (key, d.max(), int((d > 0).sum()))


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_reductions_are_within_bounds_of_torch_and_of_the_exact_sum(g, dt):
    rel_torch = {"float32": 2e-7, "float64": 5e-15}[dt]
    half_ulp = {"float32": 2.0**-24, "float64": 2.0**-53}[dt]
    for n in SIZES:
        r = reduction_input(n, dt)
        got = np.array([native.reduce(r, op) for op in ("sum", "mean", "std")]
                       + [native.reduce(r, "std", "population"), native.reduce(r, "min"), native.reduce(r, "max")])  # fmt: skip
        want = g[f"reduce/{dt}/{n}"]
        assert got[4:].tobytes() == want[4:].tobytes(), n  # min, max: exact
        both_nan = np.isnan(got) & np.isnan(want)
        rel = np.where(both_nan, 0.0, np.abs(got - want) / np.maximum(np.abs(want), 1e-300))
        assert rel.max() <= rel_torch, (n, rel)
        exact = g[f"reduce/{dt}/{n}/exact"][0]
        # float64 lanes, then one rounding: within half an ulp of the dtype (plus f64 slack).
        assert abs(got[0] - exact) <= abs(exact) * (
            half_ulp * 1.001 if dt == "float32" else 4e-16
        ), n


def test_reduction_edge_cases_follow_torch():
    assert native.reduce(np.zeros(0, np.float32), "sum") == 0.0
    assert np.isnan(native.reduce(np.zeros(0, np.float32), "mean"))
    assert np.isnan(native.reduce(np.ones(1, np.float32), "std"))
    assert native.reduce(np.ones(1, np.float32), "std", "population") == 0.0
    with pytest.raises(ValueError):
        native.reduce(np.zeros(0, np.float32), "min")
    assert np.isnan(native.reduce(np.array([1.0, np.nan, 2.0]), "max"))
    with pytest.raises(TypeError):
        native.reduce(np.ones(3, np.float16), "sum")
    with pytest.raises(ValueError):
        native.unary_into(np.ones(3, np.float32), np.ones(3, np.float32), "clamp")


@pytest.mark.parametrize("dt,rt", [("complex64", np.float32), ("complex128", np.float64)])
def test_complex_abs_and_rss_match_torch(g, dt, rt):
    z = complex_inputs((2048,), dt)
    out = np.empty(z.shape, rt)
    native.complex_abs_into(z, out)
    assert ulps(out, g[f"cabs/{dt}"]).max() <= (0 if dt == "complex64" else 1)
    for key, shape in ((f"rss/{dt}", (8, 24, 32)), (f"rss37/{dt}", (37, 8, 16))):
        c = complex_inputs(shape, dt)
        o = np.empty((1, *shape[1:]), rt)
        native.rss_into(c, o, 0)
        assert ulps(o, g[key]).max() <= 1, key  # the coil sum is torch's order; only sqrt differs
        o2 = np.empty(shape[1:], rt)
        native.rss_into(c, o2, -3)
        assert o2.tobytes() == o[0].tobytes()


_PROBE = r"""
import hashlib, numpy as np, spectramr_native as n
rng = np.random.default_rng(1)
x = rng.standard_normal((4, 256, 256)).astype(np.float32)
z = (x + 1j * x[::-1]).astype(np.complex64)
h = hashlib.sha256()
for op in ("exp", "sqrt", "log1p"):
    o = np.empty_like(x); n.unary_into(x, o, op); h.update(o.tobytes())
o = np.empty((256, 256), np.float32); n.rss_into(z, o, 0); h.update(o.tobytes())
h.update(np.array([n.reduce(x, r) for r in ("sum", "mean", "std", "min", "max")]).tobytes())
p = np.empty((4, 300, 260), np.float32); n.pad_into(x, p, [(0, 0), (22, 22), (2, 2)], "reflect"); h.update(p.tobytes())
s = np.empty((16, 4, 256, 256), np.complex64); n.stack_into([z] * 16, s); h.update(s.tobytes())
print(h.hexdigest())
"""


def test_every_kernel_is_bitwise_identical_at_one_and_four_threads():
    digests = []
    for t in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": t}
        r = subprocess.run(
            [sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True
        )
        digests.append(r.stdout.strip())
    assert digests[0] == digests[1] and len(digests[0]) == 64


def _plane_calls():
    x = np.arange(4 * 512 * 512, dtype=np.float32).reshape(4, 512, 512) % 97
    o = np.empty((4, 520, 520), np.float32)
    native.pad_into(x, o, [(0, 0), (4, 4), (4, 4)], "reflect")
    s = np.empty((3, *x.shape), np.float32)
    native.stack_into([x, x, x], s)
    r = np.empty((512, 512), np.float32)
    native.rss_into(x, r, 0)
    u = np.empty_like(x)
    native.unary_into(x, u, "exp")
    return bool(
        o[0, 0, 0] == x[0, 4, 4] and s[2].tobytes() == x.tobytes() and native.reduce(x, "sum") > 0
    )


def test_the_plane_kernels_run_in_a_forked_child_after_the_parent_ran_them():
    assert _plane_calls()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        ok = False
        try:
            ok = _plane_calls()
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
