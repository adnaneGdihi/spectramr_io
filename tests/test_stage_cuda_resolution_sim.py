"""ResolutionDegradation on CUDA (lane L9g) against the host stage, item by item.

The fraction and thickness draws are the host's (planned from each item's ``file_id``), so each
item keeps the host's window; the low-pass is a cuFFT pair against the host's ``fft2c`` pair, so
values agree to 2e-6 (float32) and 1e-12 (float64) of the peak (REPIN.md); a full window and the
stamp are exact, and NaN/Inf positions match.
"""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
P = pytest.importorskip("spectramr.data.plane.project")
pytestmark = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage

NAME = "ResolutionDegradation"
TOL = {torch.float32: 2e-6, torch.complex64: 2e-6, torch.float64: 1e-12, torch.complex128: 1e-12}


def _x(b, dtype, shape=(2, 12, 10, 5), seed=0, special=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((b, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    x = x.to(dtype)
    if special:
        (torch.view_as_real(x) if dtype.is_complex else x).view(-1)[7] = 1e-40
    return x


def _affine(z):
    return torch.diag(torch.tensor([1.0, 1.0, z, 1.0], dtype=torch.float64))


def _run(stage, entries, b):
    ids = [f"r{k}" for k in range(b)]
    host = []
    for k, fid in enumerate(ids):
        fields = {key: T.ScalarImage(tensor=v[k].clone(), affine=_affine(1.0).numpy())
                  for key, v in entries.items()}  # fmt: skip
        with T.draw_scope(fid, pass_index=0, seed=13):
            host.append(stage(T.Subject(**fields, file_id=fid)))
    aff = torch.stack([_affine(1.0)] * b)
    batch = {key: {"data": v.cuda(), "affine": aff} for key, v in entries.items()}
    dev = dict(gpu_stage.stage(NAME, batch | {"file_id": ids}, stage._plane_options()).check())
    return host, {k: v["data"].cpu() if isinstance(v, dict) else v for k, v in dev.items()}


def _close(got, want, tol, what):
    assert got.shape == want.shape and got.dtype == want.dtype, what
    gr = torch.view_as_real(got) if got.is_complex() else got
    wr = torch.view_as_real(want) if want.is_complex() else want
    assert torch.equal(gr.isnan(), wr.isnan()) and torch.equal(gr.isinf(), wr.isinf()), what
    fin = wr.isfinite()
    peak = wr[fin].abs().max().clamp_min(1e-30)
    err = (gr[fin] - wr[fin]).abs().max() / peak
    assert err <= tol, f"{what}: {float(err):.3g}"


@pytest.mark.parametrize("dtype", list(TOL))
@pytest.mark.parametrize("b", [1, 4])
def test_lowpass_matches_host(dtype, b):
    stage = P.ResolutionDegradation(fractions=[0.5, 0.75, 1.0], keys=("input", "target"))
    entries = {"input": _x(b, dtype, special=True), "target": _x(b, dtype, seed=1)}
    host, dev = _run(stage, entries, b)
    for k, h in enumerate(host):
        for key in entries:
            _close(dev[key][k], h[key].data, TOL[dtype], f"{dtype} {key} {k}")
        assert dev["resolution_degradation_record"][k] == h["resolution_degradation_record"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lowpass_and_thickness_match_host(dtype):
    stage = P.ResolutionDegradation(fractions=[0.5, 1.0], slice_thickness_mm_choices=[2.0, 3.0])
    host, dev = _run(stage, {"input": _x(4, dtype)}, 4)
    for k, h in enumerate(host):
        _close(dev["input"][k], h["input"].data, TOL[dtype], f"thick {k}")
        assert dev["resolution_degradation_record"][k] == h["resolution_degradation_record"]


def test_full_window_is_bitwise():
    stage = P.ResolutionDegradation(fractions=[1.0])
    x = _x(2, torch.float32)
    x[0, 0, 1, 2, 3] = float("nan")
    host, dev = _run(stage, {"input": x}, 2)
    for k, h in enumerate(host):
        assert torch.equal(dev["input"][k].nan_to_num(7.0), h["input"].data.nan_to_num(7.0))


def test_nonfinite_positions_match():
    stage = P.ResolutionDegradation(fractions=[0.5])
    x = _x(2, torch.float32)
    x[1, 0, 3, 3, 1] = float("inf")
    host, dev = _run(stage, {"input": x}, 2)
    for k, h in enumerate(host):
        got, want = dev["input"][k], h["input"].data
        assert torch.equal(got.isnan(), want.isnan()) and torch.equal(got.isinf(), want.isinf())
