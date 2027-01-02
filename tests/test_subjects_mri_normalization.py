"""``ImageNormalizationTransform`` and ``KSpaceNormalizationTransform`` from ``sio``."""

from __future__ import annotations

import subprocess
import sys

import pytest
from _mri_physics import GPU, alone_and_in_compose, assert_device_matches, rand, sio, subject, torch

IMAGE = [
    {"strategy": "percentile", "percentile": 0.9, "clamp": False},
    {"strategy": "percentile", "min_scale": 0.05},
    {"strategy": "minmax", "out_range": (-1.0, 1.0)},
    {"strategy": "zscore"},
    {"strategy": "none"},
]
KSPACE = [
    {},
    {"log_scaling": True},
    {"center_fraction": 0.3},
    {"scale_domain": "image", "percentile": 0.95},
    {"scale_domain": "acs", "center_fraction": 0.3, "phase_encode_axis": -1},
    {"scale_domain": "acs_window", "center_fraction": 0.3, "scale_reference": "input"},
]


def _images():
    return subject(
        input=rand(1, 16, 12, 3), target=rand(1, 16, 12, 3, seed=1), other=rand(1, 2, 2, 1)
    )


def _kspace():
    k = rand(4, 16, 12, 3, dtype=torch.complex64)
    return subject(kspace=k, input=k * 0.5, target=k * 2, kspace_source=k * 3, image=k.abs())


@pytest.mark.parametrize("options", IMAGE)
def test_an_image_is_normalized(options):
    data = _images()
    out = alone_and_in_compose(sio.ImageNormalizationTransform(**options), _images)
    assert torch.equal(out["other"].data, data["other"].data)
    x, y = data["input"].data, out["input"].data
    if options["strategy"] == "zscore":
        assert abs(float(y.mean())) < 1e-5 and abs(float(y.std()) - 1) < 1e-2
    elif options["strategy"] == "minmax":
        assert float(y.min()) == pytest.approx(-1) and float(y.max()) == pytest.approx(1)
    elif options["strategy"] == "none":
        assert torch.equal(x, y)
    elif not options.get("clamp", True):
        torch.testing.assert_close(y, x / torch.quantile(x.abs(), options["percentile"]))
    else:
        assert float(y.min()) == 0.0 and float(y.max()) == 1.0


@pytest.mark.parametrize("options", KSPACE)
def test_kspace_is_divided_by_one_scale(options):
    data = _kspace()
    out = alone_and_in_compose(sio.KSpaceNormalizationTransform(**options), _kspace)
    assert torch.equal(out["image"].data, data["image"].data)
    scale = float(out["kspace_scale"])
    assert out["kspace_normalized"] is True
    assert out["kspace_log_scaled"] is bool(options.get("log_scaling"))
    for key in ("kspace", "input", "target"):
        want = data[key].data / scale
        if options.get("log_scaling"):
            want = torch.polar(torch.log1p(want.abs()), want.angle())
        torch.testing.assert_close(out[key].data, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"scale_reference": "other"}, "unknown scale_reference 'other'"),
        ({"scale_domain": "wavelet"}, "unknown scale_domain 'wavelet'"),
        ({"scale_domain": "acs", "phase_encode_axis": -1}, "center_fraction in"),
        ({"scale_domain": "acs_window", "center_fraction": 1.5}, "center_fraction in"),
        ({"scale_domain": "acs", "center_fraction": 0.3}, "phase_encode_axis -1 or -2"),
    ],
)
def test_a_kspace_option_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        sio.KSpaceNormalizationTransform(**options)


def test_an_unknown_strategy_and_a_missing_reference_are_refused():
    with pytest.raises(ValueError, match="unknown normalization strategy 'robust'"):
        sio.ImageNormalizationTransform("robust")
    only = subject(target=rand(2, 8, 8, 1, dtype=torch.complex64))
    with pytest.raises(KeyError, match="carries no 'input'"):
        sio.KSpaceNormalizationTransform(scale_reference="input")(only)


def test_a_fresh_process_needs_no_spectramr():
    """``conftest`` sets the quantile rank rule for this process, so only a new one can tell."""
    code = (
        "import sys, torch, spectramr_io as sio\n"
        "s = sio.Subject(input=sio.ScalarImage(tensor=torch.rand(2, 8, 8, 1)))\n"
        "assert sio.KSpaceNormalizationTransform()(s)['kspace_normalized']\n"
        "assert 'spectramr' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@GPU
@pytest.mark.parametrize("options", IMAGE)
def test_image_normalization_on_cuda(options):
    stage = sio.ImageNormalizationTransform(**options)
    assert_device_matches(stage, _images, 1e-6, ("input", "target"))


@GPU
@pytest.mark.parametrize("options", KSPACE)
def test_kspace_normalization_on_cuda(options):
    stage = sio.KSpaceNormalizationTransform(**options)
    assert_device_matches(stage, _kspace, 1e-5, ("kspace", "input", "target"))
