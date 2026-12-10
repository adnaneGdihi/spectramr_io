"""The native selection kernels against the owners: bitwise, from goldens and live.

Goldens (``goldens/gen_select_golden.py``): ``core/quantile.py::robust_quantile`` (torch 2.13
rank-in-dtype rule, stride decimation; compared under that rule) and ``np.percentile`` as
``RescaleIntensity`` calls it. Live: ``torch.quantile`` of the installed torch, and both rank rules.
Live checks: ``torch.kthvalue``, ``torch.topk``, ``np.argsort(kind="stable")``, ``min``/``max``.
"""

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")

GOLDENS = Path(__file__).parent / "goldens"
RNG = np.random.default_rng(5)


def _cases(name):
    with np.load(GOLDENS / name) as z:
        ids = sorted({int(k.split("_")[0]) for k in z.files})
        return [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in ids]


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.tobytes() == b.tobytes() or bool(np.isnan(a).all() and np.isnan(b).all())


@pytest.mark.parametrize(
    "case", _cases("select_golden.npz"), ids=lambda c: f"{c['x'].dtype}-{c['x'].size}"
)
def test_quantile_rules_are_bitwise_the_owners(case, torch213_rank_rule):
    x = case["x"]
    for q, want in zip(case["q"], case["torch"], strict=True):
        got = np.asarray(native.quantile_torch(x, float(q), int(case["max"])), x.dtype)
        assert _same(got, want), f"robust_quantile q={q}: {got!r} != {want!r}"
    got = np.asarray(native.percentile_numpy(x, [float(p) for p in case["p"]]))
    for g, w, p in zip(got, case["numpy"], case["p"], strict=True):
        assert _same(g, w), f"np.percentile p={p}: {g!r} != {w!r}"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quantile_follows_the_installed_torchs_rank_rule(dtype):
    # Evenly gapped data: the float32 and float64 rank rules give different weights here.
    for n in (100, 4097, 262144, 409600):
        x = (np.cumsum(RNG.random(n)) / n * 3.0)[RNG.permutation(n)].astype(dtype)
        for q in (0.01, 0.5, 0.95, 0.99, 0.995, 0.3333):
            want = torch.quantile(torch.from_numpy(x), q).numpy()
            got = np.asarray(native.quantile_torch(x, q, 1 << 24), dtype)
            assert _same(got, want), f"n={n} q={q}: {got!r} != {want!r}"


@pytest.mark.parametrize("in_dtype", [True, False], ids=["torch<=2.13", "torch2.14"])
def test_quantile_follows_either_rank_rule_the_probe_reports(in_dtype):
    # Each rule written out: <= 2.13 ranks f32(q) * f32(n - 1); 2.14 ranks f64(f32(q)) * (n - 1).
    before = native.quantile_rank_rule()
    native.set_quantile_rank_rule(in_dtype)
    try:
        for n in (100, 4097, 262144):
            x = (np.cumsum(RNG.random(n)) / n * 3.0)[RNG.permutation(n)].astype(np.float32)
            s = torch.sort(torch.from_numpy(x)).values
            for q in (0.01, 0.5, 0.95, 0.99, 0.995, 0.3333):
                if in_dtype:
                    pos = torch.tensor(q, dtype=torch.float32) * (n - 1)
                    lo, hi, w = int(pos.floor()), int(pos.ceil()), pos - pos.floor()
                else:
                    pos = float(np.float32(q)) * (n - 1)
                    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
                    w = torch.tensor(pos - np.floor(pos), dtype=torch.float32)
                want = torch.lerp(s[lo], s[hi], w).numpy()
                got = np.float32(native.quantile_torch(x, q, 1 << 24))
                assert _same(got, want), f"in_dtype={in_dtype} n={n} q={q}: {got!r} != {want!r}"
    finally:
        native.set_quantile_rank_rule(before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16, np.uint8, np.int64])
def test_kth_minmax_argsort_topk_match_torch_and_numpy(dtype):
    x = (RNG.standard_normal(3001) * 40).astype(dtype)  # integer dtypes: many ties
    t = torch.from_numpy(x.astype(np.int64) if dtype == np.uint8 else x)
    for k in (1, 17, 1500, 3001):
        assert native.kth_value(x, k) == torch.kthvalue(t, k).values.item()
    assert native.min_max(x) == (x.min(), x.max())
    idx = np.empty(x.size, np.int64)
    native.argsort_into(x, idx)
    np.testing.assert_array_equal(idx, np.argsort(x, kind="stable"))
    for largest in (True, False):
        vals, ind = np.empty(50, dtype), np.empty(50, np.int64)
        native.topk_into(x, vals, ind, largest=largest)
        want = torch.topk(t, 50, largest=largest).values.numpy().astype(dtype)
        np.testing.assert_array_equal(vals, want)
        np.testing.assert_array_equal(x[ind], vals)


def test_nan_and_signed_zero_rules():
    x = np.array([0.5, np.nan, -1.0, 2.0], np.float32)
    assert np.isnan(native.min_max(x)[0])
    assert np.isnan(native.kth_value(x, 4)) and native.kth_value(x, 3) == 2.0
    idx = np.empty(5, np.int64)
    native.argsort_into(np.array([0.0, -0.0, np.nan, -1.0, 0.0], np.float32), idx)
    np.testing.assert_array_equal(idx, [3, 0, 1, 4, 2])  # zeros tie, kept in input order


def test_refusals():
    x = np.arange(10, dtype=np.float32)
    with pytest.raises(ValueError, match="overlap"):
        native.topk_into(x, x[:3], np.empty(3, np.int64))
    with pytest.raises(TypeError, match="dtype"):
        native.quantile_torch(np.arange(10, dtype=np.int32), 0.5)
    with pytest.raises(ValueError, match="range"):
        native.quantile_torch(x, 1.5)
    with pytest.raises(ValueError, match="non-empty"):
        native.quantile_torch(np.empty(0, np.float32), 0.5)
    with pytest.raises(ValueError, match="1-based"):
        native.kth_value(x, 0)
    with pytest.raises(ValueError, match="C-contiguous"):
        native.min_max(np.arange(12, dtype=np.float32).reshape(3, 4).T)
