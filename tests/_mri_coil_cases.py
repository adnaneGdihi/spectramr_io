"""Subjects and one configuration of every coil stage, for its host and CUDA tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sio = pytest.importorskip("spectramr_io")
from _csm_truth import fft2c

C, H, W, D = 4, 32, 24, 2


def noise(shape, seed=0, dtype=torch.complex64):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)).to(dtype)


def interleaved(z):
    return torch.view_as_real(z).permute(0, 4, 1, 2, 3).flatten(0, 1).contiguous()


def centred_fft(x):
    """``fft2c`` over axes 1 and 2 of ``(C, H, W, D)``."""
    return fft2c(x.movedim(-1, 1)).movedim(1, -1).contiguous()


def coil_maps():
    """Smooth ``(C, H, W, D)`` maps of unit coil-RSS."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    at = [(-0.6, -0.6), (-0.6, 0.6), (0.6, -0.6), (0.6, 0.6)]
    maps = torch.stack(
        [torch.exp(-((y - a) ** 2) - (x - b) ** 2) * torch.exp(1j * (a * y + b * x)) for a, b in at]
    )
    maps = maps / maps.abs().square().sum(0).sqrt()
    return maps[..., None].expand(-1, -1, -1, D).to(torch.complex64).contiguous()


def truth():
    g = torch.Generator().manual_seed(5)
    return torch.complex(torch.rand(1, H, W, D, generator=g) + 0.5, torch.zeros(1, H, W, D))


def covariance(seed=7, dtype=torch.complex128):
    a = noise((C, C), seed, torch.complex128)
    return (a @ a.conj().T / C + torch.eye(C)).to(dtype)


def coil_subject(maps=True, cov=False, file_id="f0"):
    k = centred_fft(coil_maps() * truth())
    out = {
        "input": sio.ScalarImage(tensor=k + 0.01 * noise(k.shape, 1)),
        "target": sio.ScalarImage(tensor=k.clone()),
        "kspace": sio.ScalarImage(tensor=k.clone()),
        "mask": sio.LabelMap(tensor=torch.ones(1, H, W, D)),
        "file_id": file_id,
    }
    if maps:
        out["sensitivity_complex"] = sio.ScalarImage(tensor=coil_maps())
    if cov:
        out["noise_covariance"] = covariance(dtype=torch.complex64)
    return sio.Subject(out)


def image_subject(file_id="f0"):
    g = torch.Generator().manual_seed(3)
    affine = torch.diag(torch.tensor([1.5, 1.5, 3.0, 1.0], dtype=torch.float64))
    affine[:3, 3] = torch.tensor([-20.0, -15.0, 2.0])
    x = torch.rand(1, H, W, 4, generator=g) + 0.1
    x[:, :6] = 0.0
    return sio.Subject(input=sio.ScalarImage(tensor=x, affine=affine), file_id=file_id)


def warp_artifact(path: Path, max_degree=3, scale=40.0, **fields):
    """A hardware-warp artefact of degrees 2 to ``max_degree``, its field about 1 mm."""
    degrees = [d for d in range(2, max_degree + 1) for _ in range(2 * d + 1)]
    n = len(degrees)
    doc = {
        "unit_id": "unit",
        "software_version": "v1",
        "min_degree": 2,
        "max_degree": max_degree,
        "ball_radius_mm": 60.0,
        "center_mm": [1.0, -2.0, 3.0],
        "basis_points_per_axis": 6,
        "coeffs": [scale * (i + 1) * (-1) ** i / n for i in range(n)],
        "degrees": degrees,
        "covariance": None,
        "constant_per_degree": {str(d): 0.0 for d in range(2, max_degree + 1)},
        "n_pairs": 0,
        "held_out": None,
    }
    path.write_text(json.dumps({**doc, **fields}))
    return path


ESPIRIT = {"acs_size": 12, "kernel_size": 4}

#: Per id: ``(stage of a scratch directory, subject)``. Every stage but ``ForegroundMaskExtractor``,
#: which looks for a file first and so is refused on CUDA.
CASES = {
    "dropout": (lambda d: sio.CoilDropout(probability=0.99), coil_subject),
    "subset": (lambda d: sio.CoilSubset(keep=[0, 2, 3]), coil_subject),
    "whiten_given": (lambda d: sio.CoilWhitening(covariance()), coil_subject),
    "whiten_scan": (lambda d: sio.CoilWhitening(), lambda: coil_subject(cov=True)),
    "espirit": (
        lambda d: sio.ESPIRiTSensitivityTransform(**ESPIRIT),
        lambda: coil_subject(maps=False),
    ),
    "compress": (lambda d: sio.SVDCoilCompressionOnInput(2), lambda: coil_subject(maps=False)),
    "combine_rss": (lambda d: sio.CoilCombineTransform("rss"), coil_subject),
    "combine_sense": (lambda d: sio.CoilCombineTransform("sense"), coil_subject),
    "to_real": (lambda d: sio.ComplexToRealTransform(), coil_subject),
    "unwarp": (
        lambda d: sio.HardwareUnwarp(warp_artifact(d / "warp.json"), apply_jacobian=True),
        image_subject,
    ),
    "bias_split": (
        lambda d: sio.HomomorphicBiasFieldDecomposition(image_key="input"),
        image_subject,
    ),
    "bias_correct": (lambda d: sio.HomomorphicBiasFieldCorrection(), image_subject),
}


def images(subject):
    """``{key: tensor}`` of every image and tensor entry."""
    out = {}
    for key, v in subject.items():
        if isinstance(v, sio.Image):
            out[key] = v.data
        elif isinstance(v, torch.Tensor):
            out[key] = v
    return out


def run(stage, subject, sample="s0"):
    with sio.draw_scope(sample, seed=3):
        return stage(subject)
