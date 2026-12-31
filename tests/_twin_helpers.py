"""Small tissue maps, protocols and hand-built ``.seq`` files for the scanner twin tests."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from spectramr_io.pulseq import SpinEchoProtocol, read_pulseq, write_spin_echo

GAMMA = 42.576e6


@dataclass
class Maps:
    """The TissueMaps fields the scanner reads, built by the test."""

    t1_ms: torch.Tensor
    t2_ms: torch.Tensor
    pd: torch.Tensor
    adc: torch.Tensor
    ppm: torch.Tensor
    adc_known: bool = True
    field_t: float = 3.0
    fov_mm: tuple = (224.0, 224.0)
    slice_mm: float = 5.0


def uniform_maps(ny, nx, *, t1=800.0, t2=80.0, pd=0.7, adc=1.0e-3, ppm=0.0, **kw):
    full = lambda v: torch.full((2 * ny, 2 * nx), float(v), dtype=torch.float32)  # noqa: E731
    return Maps(full(t1), full(t2), full(pd), full(adc), full(ppm), **kw)


def on_device(maps, device):
    """``maps`` with their tensors on ``device``."""
    return replace(
        maps, **{n: getattr(maps, n).to(device) for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    )


def protocol(ny=8, nx=8, **kw):
    base = {
        "tr_ms": 4000.0, "te_ms": 90.0, "matrix": (ny, nx), "fov_mm": (224.0, 224.0), "slice_mm": 5.0,
        "dwell_us": 20.0, "lines": list(range(ny)),
    }  # fmt: skip
    base.update(kw)
    return SpinEchoProtocol(**base)


def sequence(**kw):
    return read_pulseq(write_spin_echo(protocol(**kw)).encode())


def image(kspace):
    """The orthonormal centred inverse FFT over the last two axes."""
    k = np.asarray(kspace)
    k = np.fft.ifftshift(k, axes=(-2, -1))
    return np.fft.fftshift(np.fft.ifft2(k, norm="ortho"), axes=(-2, -1))


def combined(out):
    """The coil-combined magnitude ``(ny, nx)`` of a scan, lines that were not played zero."""
    k = torch.zeros_like(out.kspace).index_copy_(1, out.line_index, out.kspace)
    return abs((out.coil_maps.numpy().conj() * image(k.numpy())).sum(0))


def pair_seq(amp_hz_m, *, version=15):
    """A 90, a trapezoid, a 180, the same trapezoid and one ADC: rise 0.5 ms, flat 19.5 ms,
    lobes 35 ms apart. Written by hand, not by the writer."""
    # Block raster 10 us. Rectangular pulses of 100 us: shape [1, 1] at times [0, 100] us.
    rf90, rf180 = 0.25 / 100e-6, 0.5 / 100e-6
    if version == 15:
        rf = f"1 {rf90} 1 2 3 50 0 0 0 0 0 e\n2 {rf180} 1 2 3 50 0 0 0 0 0 r"
        adc = "1 1 10000 0 0 0 0 0 0"
    else:
        rf = f"1 {rf90} 1 2 3 0 0 0\n2 {rf180} 1 2 3 0 0 0"
        adc = "1 1 10000 0 0 0"
    # Excitation centre at 50 us. Refocusing centre at 30 050 us: block start 30 000 us.
    blocks = [
        "1 100 1 0 0 0 0 0",  # 0 .. 1000 us
        "2 2050 0 1 0 0 0 0",  # lobe 1: 1000 .. 21 500 us
        "3 850 0 0 0 0 0 0",  # .. 30 000
        "4 600 2 0 0 0 0 0",  # .. 36 000
        "5 2050 0 1 0 0 0 0",  # lobe 2: 36 000 .. 56 500
        "6 400 0 0 0 0 1 0",  # .. 60 500, ADC after the lobes
    ]
    minor = 5 if version == 15 else 4
    return "\n".join(
        ["[VERSION]", "major 1", f"minor {minor}", "revision 0", "", "[DEFINITIONS]",
         "AdcRasterTime 1e-07", "BlockDurationRaster 1e-05", "GradientRasterTime 1e-05",
         "RadiofrequencyRasterTime 1e-06", "", "[BLOCKS]", *blocks, "", "[RF]", rf, "",
         "[TRAP]", f"1 {amp_hz_m} 500 19500 500 0", "", "[ADC]", adc, "", "[SHAPES]", "",
         "shape_id 1", "num_samples 2", "1", "1", "", "shape_id 2", "num_samples 2", "0", "0",
         "", "shape_id 3", "num_samples 2", "0", "100", ""]
    ).encode()  # fmt: skip
