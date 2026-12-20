"""float16 predictions (``torch.autocast``) through the owner's promotions, on CPU and CUDA.

The 3-D owner keeps a float16 buffer: each ``+=`` is a float32 product and a float32 add rounded
to float16, and the division by the float32 count returns float32. The 2-D owner keeps a float32
buffer. With the owner's weight map the result is bitwise; with this library's map (an ``expf``
ulp away on the host) a float16 rounding can flip, so end to end is bounded in float16 ulps.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")
owner = pytest.importorskip("spectramr.infrastructure.inference.sliding_window")

from spectramr_io import gpu, window
from test_window import (
    CASES,
    IDS,
    conv,
    gap,
    owner_weight,
    run_mine,
    run_owner,
    volume,
)

CUDA = gpu.available() and torch.cuda.is_available()
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not CUDA, reason="needs CUDA and the cuda wheel")
    ),
]
#: A few float16 roundings of the accumulator (2^-10 relative each), relative to the peak.
TOL_HALF = 4e-3


def half_affine(x):
    """Elementwise, so its bits do not depend on the patch's layout (a conv's may)."""
    return (x * 1.37 - 0.25).half()


def autocast_conv(dim, cin, device):
    c = conv(dim, cin, device=device)

    def call(q):
        with torch.autocast(device_type=device, dtype=torch.float16):
            return c(q)

    out = call(torch.zeros((1, cin, *([4] * dim)), device=device))
    if out.dtype != torch.float16:
        pytest.skip(f"torch autocast on {device} does not run conv{dim}d in float16")
    return call


def acc_of(roi):
    return None if len(roi) == 3 else torch.float32


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
def test_float16_predictions_are_the_owners_bits_given_its_weight(device, shape, roi, overlap):
    x = volume(shape, device=device)
    for per_call in (1, 3) if len(roi) == 3 else (1,):
        want = run_owner(x, roi, half_affine, overlap, per_call)
        got = run_mine(
            x, roi, half_affine, overlap, owner_weight(roi, device), per_call, acc_of(roi)
        )
        assert got.dtype == want.dtype == torch.float32
        print(f"PARITY half {device} {shape} {roi} bitwise={torch.equal(got, want)}")
        assert torch.equal(got, want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
def test_autocast_end_to_end_is_within_float16_ulps(device, shape, roi, overlap):
    x = volume(shape, device=device)
    p = autocast_conv(len(roi), shape[1], device)
    want = run_owner(x, roi, p, overlap, 2)
    rec = {}
    if len(roi) == 3:
        got = window.sliding_window_inference(x, roi, p, 2, overlap, record=rec)
    else:
        got = window.sliding_window_inference_2d(x, roi, p, overlap, record=rec)
    assert rec["backend"] == device and got.dtype == want.dtype == torch.float32
    g = gap(got.cpu(), want.cpu())
    print(f"PARITY autocast {device} {shape} {roi} bitwise={torch.equal(got, want)} gap={g:.2e}")
    assert g <= TOL_HALF


@pytest.mark.parametrize("device", DEVICES)
def test_float16_chunking_and_threads_do_not_change_a_bit(device):
    x = volume((2, 1, 10, 11, 9), device=device)
    outs = [window.sliding_window_inference(x, (4, 4, 4), half_affine, k, 0.25) for k in (1, 4, 99)]
    if device == "cpu":
        outs += [
            window.sliding_window_inference(x, (4, 4, 4), half_affine, 2, 0.25, threads=t)
            for t in (1, 8)
        ]
    else:
        with pytest.raises(ValueError, match="host knob"):
            window.sliding_window_inference(x, (4, 4, 4), half_affine, 2, 0.25, threads=1)
    assert all(torch.equal(o, outs[0]) for o in outs)


@pytest.mark.skipif(not CUDA, reason="needs CUDA and the cuda wheel")
@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
def test_device_float16_stitch_is_the_hosts_bits(shape, roi, overlap):
    x = volume(shape)
    w = owner_weight(roi)
    n = window.plan(shape[2:], roi, overlap)["windows"]
    preds = [half_affine(window.extract(x, roi, overlap, k, 1)) for k in range(n)]
    host_it, dev_it = iter(preds), iter(preds)
    host = run_mine(x, roi, lambda _q: next(host_it), overlap, w, 1, acc_of(roi))
    device = run_mine(
        x.cuda(), roi, lambda _q: next(dev_it).cuda(), overlap, w.cuda(), 1, acc_of(roi)
    )
    assert torch.equal(device.cpu(), host)


@pytest.mark.parametrize("device", DEVICES)
def test_bfloat16_stays_refused(device):
    x = volume((1, 1, 8, 8, 8), device=device)
    with pytest.raises(TypeError, match="bfloat16"):
        window.sliding_window_inference(x, (4, 4, 4), lambda p: p.bfloat16())


@pytest.mark.parametrize("device", DEVICES)
def test_planted_float16_accumulation_fails_the_parity_check(device):
    """The 2-D owner accumulates float16 predictions in float32; a float16 buffer must be caught."""
    x = volume((2, 1, 11, 13), device=device)
    roi, ov, w = (4, 6), 0.25, owner_weight((4, 6), device)
    want = run_owner(x, roi, half_affine, ov)
    assert torch.equal(run_mine(x, roi, half_affine, ov, w, acc_dtype=torch.float32), want)
    wrong = run_mine(x, roi, half_affine, ov, w, acc_dtype=torch.float16)
    assert not torch.equal(wrong, want) and gap(wrong.cpu(), want.cpu()) > 1e-4
