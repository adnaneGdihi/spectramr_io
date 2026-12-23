"""The CUDA Subject stages (`--features cuda` wheel): a batch dict in, the host stage's outputs out.

The host reference is the stage itself, run through the plane (`spectramr.data.plane`) on each
item. Keys, shapes and dtypes must equal the host's; values are bitwise, NaN positions included
(a NaN's payload is the only thing allowed to differ: CUDA's arithmetic NaN is canonical).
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
from _stage_cuda_kspace import _kspace

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage


def _same(name, got, want):
    got, want = got.cpu(), torch.as_tensor(want)
    assert (got.shape, got.dtype) == (want.shape, want.dtype), name
    if got.is_complex():
        got, want = torch.view_as_real(got), torch.view_as_real(want)
    if got.is_floating_point():
        assert_bitwise(got, want, name)
        return
    assert torch.equal(got, want), f"{name}: {(got != want).sum()} values differ"


def _host(stage, entries):
    s = T.Subject(**entries)
    with T.draw_scope(str(entries.get("file_id", "x")), pass_index=0, seed=13):
        return stage(s)


def _image(x, rank4):
    return T.ScalarImage(tensor=x.unsqueeze(-1) if rank4 else x)


def _compare(name, host_items, dev, rank4):
    tensors = {k for k, v in dev.items() if isinstance(v, torch.Tensor) and v.is_cuda}
    for k in tensors:
        want = []
        for h in host_items:
            v = h[k].data if hasattr(h[k], "data") else h[k]
            want.append(v.squeeze(-1) if rank4 and v.dim() == 4 else v)
        _same(f"{name}[{k}]", dev[k], torch.stack(want))
    host_keys = {k for k, v in host_items[0].items() if hasattr(v, "data") or torch.is_tensor(v)}
    assert tensors == host_keys, (sorted(tensors), sorted(host_keys))
    from torch.utils.data import default_collate

    # host-side entries pass through and must equal the default-collated host batch
    for k in set(dev) - tensors:
        want = default_collate([h[k] for h in host_items])
        got = dev[k]
        assert type(got) is type(want), (k, type(got), type(want))
        assert (torch.equal(got, want) if torch.is_tensor(want) else got == want), (k, got, want)



AM_CASES = [
    ((2, 4, 16, 12, 3), torch.complex64, -1),
    ((2, 4, 16, 12, 3), torch.complex64, -2),
    ((3, 8, 20, 10, 1), torch.float32, -1),
    ((2, 2, 9, 7), torch.complex128, -1),
    ((1, 6, 12, 12, 2), torch.float64, -2),
]


@GPU
@pytest.mark.parametrize("nonfinite", [False, True])
@pytest.mark.parametrize("shape,dtype,axis", AM_CASES)
def test_acquired_measurement_matches_the_host(shape, dtype, axis, nonfinite):
    from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement

    rank4 = len(shape) == 4
    x = _kspace(shape, dtype, sum(shape), nonfinite=nonfinite)
    stage = AcquiredMeasurement(axis)
    host, failed = [], None
    for k in range(shape[0]):
        try:
            host.append(_host(stage, {"kspace": _image(x[k], rank4), "file_id": f"f{k}"}))
        except ValueError as exc:
            failed = failed or str(exc)
    batch = {"kspace": x.cuda(), "file_id": [f"f{k}" for k in range(shape[0])]}
    dev = gpu_stage.stage("AcquiredMeasurement", batch, {"phase_encode_axis": axis})
    if failed:
        with pytest.raises(ValueError) as exc:
            dev.check()
        assert str(exc.value) == failed
        gpu.check()  # DeviceBatch.check consumed this call's record
        return
    dev.check()
    _compare("AcquiredMeasurement", host, dev, rank4)


@GPU
def test_acquired_measurement_status_names_the_empty_slice_without_waiting():
    x = _kspace((2, 2, 8, 8, 2), torch.complex64, 3)
    x[1, :, :, :, 1] = 0
    dev = gpu_stage.stage(
        "AcquiredMeasurement",
        {"kspace": x.cuda(), "file_id": ["a", "b"]},
        {"phase_encode_axis": -1},
    )
    assert dev.status.is_cuda
    with pytest.raises(ValueError, match="b: a slice acquired no phase-encode line"):
        dev.check()


REP_DTYPES = [
    torch.complex64,
    torch.float32,
    torch.float64,
    torch.complex128,
    torch.float16,
    torch.bfloat16,
    torch.int16,
]


def _rep_input(shape, dtype, seed, nonfinite):
    x = _kspace(
        shape,
        torch.float64 if not dtype.is_complex else torch.complex128,
        seed,
        holes=False,
        nonfinite=nonfinite and (dtype.is_floating_point or dtype.is_complex),
    )
    x[..., 3, :] = 0  # one unsupported column (W axis)
    x[..., -2, :] = 0
    if not (dtype.is_floating_point or dtype.is_complex):
        return (x * 100).to(dtype)
    return x.to(dtype)


@GPU
@pytest.mark.parametrize("nonfinite", [False, True])
@pytest.mark.parametrize("mode", ["independent", "same", "full_target", "complementary"])
@pytest.mark.parametrize("dtype", REP_DTYPES)
@pytest.mark.parametrize("accel", [4.0, 2.0])
def test_rep_masking_matches_the_host(dtype, mode, accel, nonfinite):
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    shape = (3, 2, 6, 40, 2)
    x = _rep_input(shape, dtype, 5, nonfinite)
    alt = _rep_input((3, 1, 6, 40, 2), torch.float32, 9, nonfinite)
    opts = {
        "acceleration": accel,
        "center_fraction": 0.08,
        "mode": mode,
        "seed": 3,
        "pattern": "cartesian_1d",
    }
    stage = ComplementaryRepMasking(**opts)
    fids = ["scan_a", 7, "scan_c"]
    host = [
        _host(
            stage,
            {
                "input": T.ScalarImage(tensor=x[k]),
                "input_alt": T.ScalarImage(tensor=alt[k]),
                "file_id": fids[k],
            },
        )
        for k in range(3)
    ]
    batch = {"input": x.cuda(), "input_alt": alt.cuda(), "file_id": fids}
    dev = gpu_stage.stage("ComplementaryRepMasking", batch, opts).check()
    _compare("ComplementaryRepMasking", host, dev, False)


@GPU
def test_rep_masking_takes_slice_index_for_a_single_slice():
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    x = _rep_input((2, 1, 4, 32), torch.complex64, 2, False)
    opts = {
        "acceleration": 4.0,
        "center_fraction": 0.1,
        "mode": "complementary",
        "seed": 0,
        "pattern": "cartesian_1d",
    }
    st = ComplementaryRepMasking(**opts)
    host = [
        _host(st, {"input": _image(x[k], True), "file_id": "f", "slice_index": 5 + k})
        for k in range(2)
    ]
    batch = {"input": x.cuda(), "file_id": ["f", "f"], "slice_index": torch.tensor([5, 6])}
    _compare("rep", host, gpu_stage.stage("ComplementaryRepMasking", batch, opts).check(), True)


@GPU
@pytest.mark.parametrize("pattern", ["poisson_disk", "radial", "golden_angle", "spiral"])
@pytest.mark.parametrize("mode", ["independent", "complementary"])
def test_rep_masking_grid_patterns_equal_the_host(pattern, mode):
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    x = _rep_input((2, 1, 48, 40, 2), torch.complex64, 4, False)
    opts = {
        "acceleration": 3.0,
        "center_fraction": 0.1,
        "mode": mode,
        "seed": 1,
        "pattern": pattern,
    }
    stage = ComplementaryRepMasking(**opts)
    fids = ["a", "b"]
    try:
        host = [
            _host(stage, {"input": T.ScalarImage(tensor=x[k]), "file_id": fids[k]})
            for k in range(2)
        ]
    except ValueError as e:  # the owner's own refusal (5% tolerance): the device must refuse too
        with pytest.raises(ValueError):
            gpu_stage.stage(
                "ComplementaryRepMasking", {"input": x.cuda(), "file_id": fids}, opts
            ).check()
        pytest.skip(f"the host refuses this grid: {e}")
    dev = gpu_stage.stage(
        "ComplementaryRepMasking", {"input": x.cuda(), "file_id": fids}, opts
    ).check()
    _compare("rep", host, dev, False)


@GPU
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["same", "full_target", "complementary"])
@pytest.mark.parametrize("accel", [2.0, 3.0])
def test_rep_masking_equispaced_matches_the_host_on_items_with_their_own_window(
    dtype, mode, accel
):
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    x = _kspace((3, 2, 6, 40, 2), torch.complex128 if dtype.is_complex else torch.float64, 5,
                holes=False)  # fmt: skip
    for k, (lo, hi) in enumerate([(3, 37), (0, 40), (6, 31)]):
        x[k, :, :, :lo] = 0
        x[k, :, :, hi:] = 0
    x[0, :, :, 3, 1] = 0  # the slices of one item may acquire different lines
    x = x.to(dtype)
    opts = {
        "acceleration": accel,
        "center_fraction": 0.2,
        "mode": mode,
        "seed": 3,
        "pattern": "equispaced",
    }
    stage = ComplementaryRepMasking(**opts)
    fids = ["scan_a", 7, "scan_c"]
    host = [
        _host(stage, {"input": T.ScalarImage(tensor=x[k]), "file_id": fids[k]}) for k in range(3)
    ]
    batch = {"input": x.cuda(), "file_id": fids}
    dev = gpu_stage.stage("ComplementaryRepMasking", batch, opts).check()
    _compare("rep", host, dev, False)
    x[1, :, :, 9] = 0
    with pytest.raises(ValueError, match="already undersampled") as want:
        _host(stage, {"input": T.ScalarImage(tensor=x[1]), "file_id": 7})
    with pytest.raises(ValueError, match="already undersampled") as got:
        gpu_stage.stage("ComplementaryRepMasking", {"input": x.cuda(), "file_id": fids},
                        opts).check()  # fmt: skip
    assert str(got.value).endswith(str(want.value))
    # Items 0 and 1 hold line 36; item 2 (6..31) holds no multiple of 36 and there is no block.
    opts |= {"acceleration": 36.0, "center_fraction": 0.0}
    x[1, :, :, 9] = 1
    with pytest.raises(ValueError, match="nothing would be sampled") as want:
        _host(ComplementaryRepMasking(**opts),
              {"input": T.ScalarImage(tensor=x[2]), "file_id": "scan_c"})  # fmt: skip
    with pytest.raises(ValueError, match="nothing would be sampled") as got:
        gpu_stage.stage("ComplementaryRepMasking", {"input": x.cuda(), "file_id": fids},
                        opts).check()  # fmt: skip
    assert str(got.value).endswith(str(want.value))
