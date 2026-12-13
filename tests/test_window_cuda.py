"""The sliding-window device path against the host path and the Python owner on CUDA.

The device gather is the owner's patches bit for bit; the device overlap-add is the host's bit for
bit given the same weight (one thread per voxel, windows in the owner's order, explicit-rounding
intrinsics). The device Gaussian multiplies by the reciprocal of the divisor as torch's CUDA
kernels do and takes the correctly rounded ``exp_f32`` where torch calls CUDA ``expf``; its
distance from the owner's map is printed as ``PARITY`` lines.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")
owner = pytest.importorskip("spectramr.infrastructure.inference.sliding_window")

from spectramr_io import gpu, window  # noqa: E402

from test_window import (  # noqa: E402
    CASES,
    IDS,
    TOL,
    bitwise,
    conv,
    gap,
    identity,
    owner_weight,
    run_mine,
    run_owner,
    volume,
)

CUDA = gpu.available() and torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")


def dev(t):
    return t.to("cuda")


@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
def test_device_windows_are_the_owners_patches(shape, roi, overlap):
    x = volume(shape, device="cuda")
    seen = []
    run_owner(x, roi, lambda p: seen.append(p.clone()) or p, overlap)
    got = window.extract(x, roi, overlap)
    assert got.device == x.device and torch.equal(got, torch.cat(seen))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.float64, torch.complex128])
def test_device_gather_moves_every_element_size(dtype):
    x = (volume((2, 1, 7, 9, 6)) * 10).to(dtype)
    assert torch.equal(
        window.extract(dev(x), (4, 4, 4), 0.5).cpu(), window.extract(x, (4, 4, 4), 0.5)
    )


@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
@pytest.mark.parametrize("pred", ["identity", "conv"])
def test_device_stitch_is_the_hosts_bits(shape, roi, overlap, pred):
    x = volume(shape)
    acc = None if len(roi) == 3 else torch.float32
    p = identity if pred == "identity" else conv(len(roi), shape[1])
    w = owner_weight(roi)
    n = window.plan(shape[2:], roi, overlap)["windows"]
    # The same host predictions fed to both stitches, so only the stitch is compared.
    preds = [p(window.extract(x, roi, overlap, k, 1)) for k in range(n)]
    host_it, dev_it = iter(preds), iter(preds)
    host = run_mine(x, roi, lambda _q: next(host_it), overlap, w, 1, acc)
    device = run_mine(dev(x), roi, lambda _q: dev(next(dev_it)), overlap, dev(w), 1, acc)
    assert torch.equal(device.cpu(), host)


@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float64, None),
        (torch.complex64, None),
        (torch.complex128, None),
        (torch.float64, torch.float32),
    ],
)
def test_device_dtype_pairs_are_the_hosts_bits(dtypes):
    pred_dtype, acc = dtypes
    x = volume((2, 1, 7, 9, 6), pred_dtype)
    roi, ov, w = (4, 4, 4), 0.5, owner_weight((4, 4, 4))
    host = run_mine(x, roi, identity, ov, w, 3, acc)
    device = run_mine(dev(x), roi, identity, ov, dev(w), 3, acc)
    assert device.dtype == host.dtype and torch.equal(device.cpu(), host)


@pytest.mark.parametrize("shape,roi,overlap", CASES, ids=IDS)
def test_device_end_to_end_matches_the_owner_on_cuda(shape, roi, overlap):
    x = volume(shape, device="cuda")
    p = conv(len(roi), shape[1], device="cuda")
    want = run_owner(x, roi, p, overlap, 2)
    rec = {}
    if len(roi) == 3:
        got = window.sliding_window_inference(x, roi, p, 2, overlap, record=rec)
    else:
        got = window.sliding_window_inference_2d(x, roi, p, overlap, record=rec)
    assert rec["backend"] == "cuda" and got.device == x.device
    g = gap(got.cpu(), want.cpu())
    print(f"PARITY cuda e2e {shape} {roi} bitwise={bitwise(got, want)} gap={g:.2e}")
    assert g <= TOL


@pytest.mark.parametrize("roi", [(4, 4, 4), (5, 6, 7), (1, 8, 8), (16, 3, 9)])
def test_device_gaussian_follows_torch_cuda(roi):
    got = window.weight(roi, device="cuda")
    want = owner_weight(roi, device="cuda")
    ulp = ((got - want).abs() / torch.finfo(torch.float32).eps / want).max().item()
    print(f"PARITY cuda weight {roi} max_rel_ulp={ulp:.2f} bitwise={torch.equal(got, want)}")
    assert ulp <= 3.0
    assert torch.equal(window.weight(roi, "constant", device="cuda").cpu(), torch.ones(roi))


def test_non_finite_values_on_the_device():
    x = volume((1, 1, 6, 9, 7))
    x.view(-1)[[3, 50, 51, 120]] = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), float("inf")]
    )
    w = owner_weight((4, 4, 4))
    host = run_mine(x, (4, 4, 4), identity, 0.5, w)
    device = run_mine(dev(x), (4, 4, 4), identity, 0.5, dev(w)).cpu()
    gap(device, host)
    assert bitwise(device, host)


def test_the_device_path_never_synchronises_through_torch():
    x = volume((2, 1, 10, 11, 9), device="cuda")
    window.sliding_window_inference(x, (4, 4, 4), identity, 2)  # warm: init, NVRTC, allocator
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        window.sliding_window_inference(x, (4, 4, 4), identity, 2)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_mixed_devices_raise():
    x = volume((1, 1, 8, 8, 8))
    acc = torch.zeros((1, 1, 8, 8, 8), device="cuda")
    pred = window.extract(x, (4, 4, 4), 0.5, 0, 1)
    with pytest.raises(ValueError, match="nothing is moved"):
        window.accumulate(acc, pred, window.weight((4, 4, 4), device="cuda"), (4, 4, 4), 0.5, 0)
