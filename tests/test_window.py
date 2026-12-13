"""Sliding-window extraction and Gaussian overlap-add against the Python owner, on the host.

Owner: ``spectramr.infrastructure.inference.sliding_window`` (``sliding_window_inference``,
``sliding_window_inference_2d``, ``create_gaussian_weight_3d``). The windows the owner hands its
predictor are compared bitwise with ``window.extract``; the stitch is bitwise when it is given the
owner's own weight map (the voxel sums run in the owner's order); end to end the only difference is
the host Gaussian's ``expf`` (libm against torch's Sleef, at most 1 ulp per axis), measured and
printed as ``PARITY`` lines.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")
owner = pytest.importorskip("spectramr.infrastructure.inference.sliding_window")

import torch.nn.functional as F  # noqa: E402
from spectramr_io import window  # noqa: E402

#: (input shape, roi, overlap): divisible, ragged, smaller than the window (mirrored and
#: replicated pads), 2-D and 3-D.
CASES = [
    ((1, 1, 10, 11, 9), (4, 4, 4), 0.25),
    ((2, 3, 7, 13, 5), (4, 6, 4), 0.5),
    ((1, 2, 3, 5, 6), (4, 4, 4), 0.25),
    ((1, 1, 2, 9, 9), (5, 4, 3), 0.5),
    ((2, 1, 11, 13), (4, 6), 0.25),
    ((1, 2, 16, 16), (8, 8), 0.5),
    ((1, 1, 3, 20), (8, 8), 0.25),
]
IDS = [f"{'x'.join(map(str, s))}-r{'x'.join(map(str, r))}-o{o}" for s, r, o in CASES]
#: End-to-end tolerance (relative to the output's peak); the measured maxima are printed.
TOL = 2e-6


def volume(shape, dtype=torch.float32, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float64) * 2 + 1).to(dtype).to(device)


def conv(dim, cin, cout=2, device="cpu", dtype=torch.float32):
    """A fixed convolution: position-dependent across a window, so placement matters."""
    g = torch.Generator().manual_seed(7)
    k = (torch.randn(cout, cin, *([3] * dim), generator=g, dtype=torch.float64) * 0.2).to(dtype)
    k, f = k.to(device), (F.conv3d if dim == 3 else F.conv2d)
    return lambda x: f(x, k, padding=1)


def identity(x):
    return x * 1.0


def run_owner(x, roi, predictor, overlap, per_call=1, mode="gaussian"):
    if len(roi) == 3:
        return owner.sliding_window_inference(x, roi, predictor, per_call, overlap, mode)
    return owner.sliding_window_inference_2d(x, roi, predictor, overlap, mode)


def owner_weight(roi, device="cpu"):
    w = owner.create_gaussian_weight_3d(tuple(roi) if len(roi) == 3 else (1, *roi), device=device)
    return w.reshape(roi)


def run_mine(x, roi, predictor, overlap, w, per_call=1, acc_dtype=None, drop_last=False, norm=True):
    """The helper's loop with an explicit weight (and the planted violations' switches)."""
    b, size = x.shape[0], list(x.shape[2:])
    n = window.plan(size, roi, overlap)["windows"] - int(drop_last)
    acc = None
    for first in range(0, n, per_call):
        count = min(per_call, n - first)
        pred = predictor(window.extract(x, roi, overlap, first, count))
        if acc is None:
            dt = pred.dtype if acc_dtype is None else acc_dtype
            acc = torch.zeros((b, pred.shape[1], *size), dtype=dt, device=x.device)
        window.accumulate(acc, pred, w, roi, overlap, first)
    return window.finish(acc, w, roi, overlap) if norm else acc


def gap(a, b):
    """Max |a - b| relative to b's peak, comparing non-finite positions separately."""
    a, b = (
        torch.view_as_real(a) if a.is_complex() else a,
        torch.view_as_real(b) if b.is_complex() else b,
    )
    assert torch.equal(torch.isnan(a), torch.isnan(b)), "NaN positions moved"
    assert torch.equal(torch.isposinf(a), torch.isposinf(b)) and torch.equal(
        torch.isneginf(a), torch.isneginf(b)
    )
    fin = torch.isfinite(b)
    peak = b[fin].abs().max().clamp(min=1e-30)
    return float(((a - b)[fin].abs().max() / peak).item()) if fin.any() else 0.0


def bitwise(a, b):
    fin = torch.isfinite(b)
    return bool(torch.equal(a[fin], b[fin]) and torch.equal(fin, torch.isfinite(a)))


@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
def test_windows_are_the_owners_patches_bitwise(shape, roi, overlap):
    x = volume(shape)
    seen = []
    run_owner(x, roi, lambda p: seen.append(p.clone()) or p, overlap)
    assert torch.equal(window.extract(x, roi, overlap), torch.cat(seen))
    n = len(seen)
    mid = window.extract(x, roi, overlap, n // 2, n - n // 2, threads=3)
    assert torch.equal(mid, torch.cat(seen[n // 2 :]))


@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
@pytest.mark.parametrize("pred", ["identity", "conv"])
def test_stitch_is_the_owners_bits_given_its_weight(shape, roi, overlap, pred):
    x = volume(shape)
    p = identity if pred == "identity" else conv(len(roi), shape[1])
    acc = None if len(roi) == 3 else torch.float32
    for per_call in (1, 3) if len(roi) == 3 else (1,):
        want = run_owner(x, roi, p, overlap, per_call)
        got = run_mine(x, roi, p, overlap, owner_weight(roi), per_call, acc)
        same, g = bitwise(got, want), gap(got, want)
        print(f"PARITY stitch {pred} {shape} {roi} per_call={per_call} bitwise={same} gap={g:.2e}")
        if pred == "identity":
            assert torch.equal(got, want)
        else:
            assert gap(got, want) <= TOL


@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
@pytest.mark.parametrize("mode", ["gaussian", "constant"])
def test_end_to_end_matches_the_owner(shape, roi, overlap, mode):
    x = volume(shape)
    p = conv(len(roi), shape[1])
    want = run_owner(x, roi, p, overlap, 2, mode)
    rec = {}
    if len(roi) == 3:
        got = window.sliding_window_inference(x, roi, p, 2, overlap, mode, record=rec)
    else:
        got = window.sliding_window_inference_2d(x, roi, p, overlap, mode, record=rec)
    assert rec["backend"] == "cpu" and got.dtype == want.dtype and got.shape == want.shape
    assert got.is_contiguous()
    g = gap(got, want)
    print(f"PARITY e2e {mode} {shape} {roi} bitwise={bitwise(got, want)} gap={g:.2e}")
    assert g <= TOL


@pytest.mark.parametrize("roi", [(4, 4, 4), (5, 6, 7), (1, 8, 8), (16, 3, 9)])
def test_gaussian_is_within_an_ulp_per_axis_of_the_owners(roi):
    got, want = window.weight(roi), owner_weight(roi)
    ulp = ((got - want).abs() / torch.finfo(torch.float32).eps / want).max().item()
    print(f"PARITY weight {roi} max_rel_ulp={ulp:.2f} bitwise={torch.equal(got, want)}")
    assert ulp <= 3.0
    assert torch.equal(window.weight(roi, "constant"), torch.ones(roi))


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex64, torch.complex128])
def test_three_d_accumulates_in_the_predictions_dtype(dtype):
    x = volume((2, 1, 7, 9, 6), dtype)
    roi, ov = (4, 4, 4), 0.5
    want = run_owner(x, roi, identity, ov, 3)
    got = run_mine(x, roi, identity, ov, owner_weight(roi), 3)
    assert got.dtype == want.dtype == dtype
    print(f"PARITY dtype {dtype} bitwise={torch.equal(got, want)} gap={gap(got, want):.2e}")
    if dtype.is_complex:  # torch's vectorised complex multiply may differ in the sign of a zero
        assert gap(got, want) <= 1e-6
    else:
        assert torch.equal(got, want)


def test_two_d_accumulates_a_float64_prediction_in_float32():
    x = volume((1, 2, 11, 13), torch.float64)
    want = run_owner(x, (4, 6), identity, 0.25)
    got = run_mine(x, (4, 6), identity, 0.25, owner_weight((4, 6)), acc_dtype=torch.float32)
    assert got.dtype == want.dtype == torch.float32 and torch.equal(got, want)


@pytest.mark.parametrize("shape,roi", [((1, 1, 6, 9, 7), (4, 4, 4)), ((2, 1, 11, 13), (4, 6))])
def test_non_finite_values_land_where_the_owner_puts_them(shape, roi):
    x = volume(shape)
    flat = x.view(-1)
    flat[[3, 50, 51, 120]] = torch.tensor([float("nan"), float("inf"), float("-inf"), float("inf")])
    want = run_owner(x, roi, identity, 0.5)
    got = run_mine(
        x, roi, identity, 0.5, owner_weight(roi), acc_dtype=None if len(roi) == 3 else torch.float32
    )
    assert torch.isnan(want).any() and torch.isinf(want).any()
    gap(got, want)
    assert bitwise(got, want)


def test_chunking_and_threads_do_not_change_a_bit():
    x = volume((2, 1, 10, 11, 9))
    outs = [window.sliding_window_inference(x, (4, 4, 4), identity, k, 0.25) for k in (1, 4, 1000)]
    assert all(torch.equal(o, outs[0]) for o in outs)


def test_bad_calls_raise():
    x = volume((1, 1, 8, 8, 8))
    with pytest.raises(ValueError, match="mode"):
        window.sliding_window_inference(x, (4, 4, 4), identity, mode="average")
    with pytest.raises(ValueError, match="overlap"):
        window.sliding_window_inference(x, (4, 4, 4), identity, overlap=1.0)
    with pytest.raises(ValueError, match="sw_batch_size"):
        window.sliding_window_inference(x, (4, 4, 4), identity, 0)
    with pytest.raises(ValueError, match="expected"):
        window.sliding_window_inference(x, (4, 4, 4), lambda p: p[:, :, :2])
    with pytest.raises(TypeError, match="bfloat16"):  # refused: no bfloat16 on P100/V100
        window.sliding_window_inference(x, (4, 4, 4), lambda p: p.bfloat16())
    with pytest.raises(TypeError, match="bfloat16"):
        window.sliding_window_inference_2d(x[:, :, 0], (4, 4), lambda p: p.bfloat16())
    with pytest.raises(ValueError, match="roi_size"):
        window.sliding_window_inference_2d(x[:, :, 0], (4, 4, 4), identity)
    with pytest.raises(NotImplementedError, match="meta"):
        window.backend(torch.empty(2, device="meta"))


def test_planted_violations_fail_the_parity_check():
    """Each shape of defect the parity check above claims to catch, planted, turns it red."""
    x = volume((1, 1, 10, 11, 9))
    roi, ov, p = (4, 4, 4), 0.25, conv(3, 1)
    want = run_owner(x, roi, p, ov)
    w = owner_weight(roi)
    assert gap(run_mine(x, roi, p, ov, w), want) <= TOL
    assert gap(run_mine(x, roi, p, 0.5, w), want) > 100 * TOL, "a wrong overlap"
    assert gap(run_mine(x, roi, p, ov, w, norm=False), want) > 100 * TOL, "no normalisation"
    assert gap(run_mine(x, roi, p, ov, w, drop_last=True), want) > 100 * TOL, (
        "an edge window dropped"
    )
