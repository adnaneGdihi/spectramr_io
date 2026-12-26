"""Slice timing against nibabel's slice order and an analytic course, and the quality measures
against numpy."""

import nibabel as nib
import numpy as np
import pytest
import torch
from spectramr_io import _native
from spectramr_io.fmri import (
    correct_slice_timing,
    dvars,
    framewise_displacement,
    percent_signal_change,
    seed_correlation,
    slice_times_from_header,
    tsnr,
)

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def header(code, n=7, duration=50.0, unit="msec"):
    h = nib.Nifti1Header()
    h.set_data_shape((4, 4, n, 3))
    h.set_dim_info(slice=2)
    h.set_xyzt_units("mm", unit)
    h["slice_code"], h["slice_duration"] = code, duration
    h["slice_start"], h["slice_end"] = 0, n - 1
    return h


def attrs(h):
    return {
        "dim_info": h.get_dim_info(),
        "slice_code": int(h["slice_code"]),
        "slice_duration": float(h["slice_duration"]),
        "xyzt_units": h.get_xyzt_units(),
        "slice_start": int(h["slice_start"]),
        "slice_end": int(h["slice_end"]),
    }


@pytest.mark.parametrize("n", [6, 7])
@pytest.mark.parametrize("code", range(1, 7))
def test_slice_times_match_nibabel(code, n):
    h = header(code, n)
    want = np.array(h.get_slice_times()) / 1000
    np.testing.assert_allclose(slice_times_from_header(attrs(h), (4, 4, n, 3)), want)


def test_slice_times_from_a_file(tmp_path):
    img = nib.Nifti1Image(np.zeros((4, 4, 6, 3), np.float32), np.eye(4), header(3, 6, 0.1, "sec"))
    img.to_filename(str(tmp_path / "f.nii"))
    _, meta = _native.read_nifti(str(tmp_path / "f.nii"))
    got = slice_times_from_header(meta, (4, 4, 6, 3))
    np.testing.assert_allclose(got, [0, 0.3, 0.1, 0.4, 0.2, 0.5], atol=1e-6)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"slice_code": 0}, "slice order"),
        ({"slice_duration": 0.0}, "slice_duration"),
        ({"xyzt_units": ("mm", "unknown")}, "time unit"),
        ({"slice_start": 1}, "do not cover"),
        ({"dim_info": (None, None, None)}, "slice_axis"),
    ],
)
def test_an_incomplete_header_is_refused(change, match):
    with pytest.raises(ValueError, match=match):
        slice_times_from_header(attrs(header(1)) | change, (4, 4, 7, 3))


@pytest.mark.parametrize("device", DEVICES)
def test_slice_timing_restores_the_course_at_the_reference_time(device):
    tr, n = 2.0, 128
    times = np.array([0.0, 1.0, 0.5, 1.5])
    t = np.arange(n)[None] * tr + times[:, None]

    def course(at):
        return 100 + np.sin(2 * np.pi * 0.03 * at) + 0.5 * np.cos(2 * np.pi * 0.071 * at)

    series = torch.as_tensor(course(t), dtype=torch.float32, device=device)
    got = correct_slice_timing(series, times, tr, slice_axis=0, reference_s=1.0)
    want = course(np.arange(n)[None] * tr + 1.0)
    assert got.dtype == torch.float32 and got.device.type == device
    error = np.abs(got.cpu().numpy() - want)
    assert error[:, 8:-8].max() < 0.02 and error.max() < 0.3, (error[:, 8:-8].max(), error.max())
    assert np.abs(series.cpu().numpy() - want)[:, 8:-8].max() > 0.3
    with pytest.raises(ValueError, match="slice times"):
        correct_slice_timing(series, times[:3], tr, slice_axis=0, reference_s=1.0)
    with pytest.raises(ValueError, match="lie in"):
        correct_slice_timing(series, times * 2, tr, slice_axis=0, reference_s=1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_quality_measures_match_numpy(device):
    x = np.random.default_rng(0).normal(100, 3, (3, 4, 50))
    x[0, 0] = 0
    y = torch.as_tensor(x, device=device)
    mask = torch.ones((3, 4), dtype=torch.bool, device=device)
    mask[0] = False
    with np.errstate(invalid="ignore"):
        want = np.nan_to_num(x.mean(-1) / x.std(-1, ddof=1))
        percent = np.nan_to_num(100 * (x / x.mean(-1, keepdims=True) - 1))
    np.testing.assert_allclose(tsnr(y).cpu(), want)
    np.testing.assert_allclose(percent_signal_change(y).cpu(), percent, atol=1e-9)
    step = np.diff(x[1:], axis=-1)
    np.testing.assert_allclose(dvars(y, mask).cpu()[1:], np.sqrt((step**2).mean((0, 1))))
    motion = torch.tensor([[0.0] * 6, [1.0, -2.0, 0.5, 0.01, -0.02, 0.0]], dtype=torch.float64)
    assert float(framewise_displacement(motion, angles="rad")[1]) == pytest.approx(3.5 + 1.5)
    degrees = motion.clone()
    degrees[:, 3:] = torch.rad2deg(motion[:, 3:])
    assert float(framewise_displacement(degrees, angles="deg")[1]) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="angles"):
        framewise_displacement(motion, angles="turns")

    trend = np.arange(50.0)
    z = x + 0.2 * trend
    z[0, 0] = 0
    seed = torch.zeros((3, 4), dtype=torch.bool, device=device)
    seed[1, :2] = True
    got = seed_correlation(torch.as_tensor(z, device=device), seed, confounds=trend).cpu().numpy()
    basis = np.stack([np.ones(50), trend], 1)
    left = z.reshape(12, 50).T
    left = (left - basis @ np.linalg.lstsq(basis, left, rcond=None)[0]).T
    ref = left[4:6].mean(0)
    assert got[0, 0] == 0
    for v in range(1, 12):
        assert got.reshape(-1)[v] == pytest.approx(np.corrcoef(left[v], ref)[0, 1])
