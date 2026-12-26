"""Spin echoes, their images and a small labelled head for the measured-object tests."""

from __future__ import annotations

import torch
from spectramr_io.measured_labels import class_values
from spectramr_io.pulseq import SpinEchoProtocol, read_pulseq, write_spin_echo
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.tissue_maps import TissueMaps

N = 32
FOV = (224.0, 224.0)
NAMES = ("background", "white_matter", "cortical_grey", "csf")
KW = {"fov_mm": FOV, "slice_mm": 5.0}


def spin_echo(tr_ms: float, te_ms: float, dwell_us: float = 4.0):
    protocol = SpinEchoProtocol(
        tr_ms=tr_ms, te_ms=te_ms, matrix=(N, N), fov_mm=FOV, slice_mm=5.0,
        dwell_us=dwell_us, lines=range(N),
    )  # fmt: skip
    return read_pulseq(write_spin_echo(protocol).encode())


def image_of(kspace):
    """The complex image of centred ``(line, nx)`` k-space."""
    shifted = torch.fft.ifftshift(kspace, dim=(-2, -1))
    return torch.fft.fftshift(torch.fft.ifft2(shifted, norm="ortho"), dim=(-2, -1))


def replay(seq, maps, field_t: float, **scanner):
    condition = ScannerCondition(field_t, 1, coil_seed=None, **scanner)
    return image_of(scan(seq, maps, condition, noise_seed=None).kspace[0])


def error(got, want, where=None) -> float:
    if where is not None:
        got, want = got * where, want * where
    return float((got - want).norm() / want.norm())


def labels(device: str = "cpu"):
    out = torch.zeros(N, N, dtype=torch.uint8, device=device)
    out[4:-4, 4:-4] = 1
    out[8:-8, 8:-8] = 2
    out[12:-12, 12:-12] = 3
    return out


def truth(field_t: float, device: str = "cpu", density: float = 1.0) -> TissueMaps:
    """A head whose maps are known: the class values times a smooth density."""
    lab = labels(device)
    values = [class_values(n, field_t) for n in NAMES[1:]]

    def of(key: str, empty: float):
        column = [empty] + [v[key] for v in values]
        return torch.tensor(column, dtype=torch.float32, device=device)[lab.long()]

    ramp = torch.linspace(0.8, 1.2, N, device=device)
    pd = of("pd", 0.0) * ramp[None, :] * density
    zero = torch.zeros_like(pd)
    return TissueMaps(
        t1_ms=of("t1", 1.0), t2_ms=of("t2", 1.0), pd=pd, adc=of("adc", 0.0), ppm=zero,
        labels=lab, lesion=zero, adc_known=True, field_t=field_t, label_names=NAMES,
        oversample=1, **KW,
    )  # fmt: skip
