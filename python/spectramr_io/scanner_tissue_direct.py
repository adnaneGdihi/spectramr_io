"""The samples of a play by tissue as plain sums over its occupied cells, for a small slice.

A slice of 64 x 64 has a few thousand occupied cells. Summing them for every sample is one matrix product
for all coils and densities; it needs no fit, and its time does not depend on the off-resonance or on
how many head poses there are to tell apart, as that of ``scanner_tissue_fit`` does.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from spectramr_io.scanner_tissue_fit import Cells, Rows, Seen

__all__ = ["images_of", "summed", "worth"]

#: Phase factors ``(sample, cell)`` held at once.
_CHUNK = 1 << 24
#: Cells whose sum takes as long as one image of the fit, measured with 64 x 64 and 96 x 96 on a Tesla V100
#: and on 8 cores.
_CELLS_OF_IMAGE = {"cuda": 1000, "cpu": 250}


def images_of(seen: Seen, cells: Cells, times: Any) -> float:
    """About how many images a fit of one pose needs: two for every turn by which the B0 field drives
    the cells apart from the first to the last of ``times`` ``(readout, sample)`` s, and five for
    the decay and the tissues, whose chemical shifts are few."""
    hz = seen.b0.flatten()[cells.index]
    return 5.0 + 2.0 * float(hz.max() - hz.min()) * float(times.max() - times.min())


def worth(cells: Cells, images: float) -> bool:
    """Whether the sum over the cells is the faster way for a fit of so many ``images``."""
    return len(cells.pd) <= _CELLS_OF_IMAGE.get(cells.pd.device.type, 250) * images


@contextmanager
def _single_precision(device: str) -> Iterator[None]:
    """Products of float32 as they are, also where a training allows TF32 or autocasts to float16."""
    import torch

    flags = torch.backends.cuda.matmul
    before = flags.allow_tf32
    flags.allow_tf32 = False
    try:
        with torch.autocast(device, enabled=False):
            yield
    finally:
        flags.allow_tf32 = before


def summed(
    seen: Seen, rows: Rows, cells: Cells, at: Any, share: Any, place: Any, parts: Any
) -> Any:
    """``(density * coil, coherence, sample)``. ``at`` ``(3, coherence, sample)`` is the place of a sample
    in cycles per cell and ``place`` ``(3, cell)`` that of the cells, ``share`` ``(coherence, sample)`` what a
    sample takes, and ``parts`` ``(density, cell)`` real."""
    import torch

    count, nx = share.shape
    out = share.new_empty((len(parts) * len(seen.coils), count, nx))
    every = torch.zeros_like(rows.pose) if seen.poses is None else rows.pose
    hertz = cells.ppm_hz
    wide = max(1, _CHUNK // (nx * len(cells.pd)))
    for pose in torch.unique(every).tolist():
        hz, coils = seen.fields(rows.pose.new_tensor([pose]), cells)
        # Real columns, so that the product is a real one.
        seen_by = (parts[:, None] * coils[0]).flatten(0, 1) * cells.pd
        columns = torch.view_as_real(seen_by.mT.contiguous())  # (cell, column, 2)
        columns = torch.cat([columns[..., 0], columns[..., 1]], 1)
        for some in (every == pose).nonzero().flatten().split(wide):
            group = rows.group[some]
            t, tau = rows.t[group], rows.at_tau[group]
            start = rows.start(seen, some, cells)[:, None]
            turns = t[..., None] * (hz[0] + hertz)
            turns = torch.addmm(turns.flatten(0, 1), at[:, some].flatten(1).mT, place)
            size = -t[..., None] / cells.t2_s
            if cells.t2_prime_s is not None:
                size -= (tau[:, None] + t).abs()[..., None] / cells.t2_prime_s
            size = size.float().exp_()
            if cells.spread is not None:
                total = (tau[:, None] + t)[..., None]
                for spread in cells.spread:
                    size *= torch.sinc(spread * total).float()
            angle = (-2.0 * math.pi * (turns - turns.round())).float().view_as(size)
            wave = (torch.polar(size, angle) * start).flatten(0, 1)
            with _single_precision(out.device.type):
                real, imag = (v @ columns for v in (wave.real, wave.imag))
            (rr, ri), (ir, ii) = real.chunk(2, 1), imag.chunk(2, 1)
            got = torch.complex(rr - ii, ri + ir)
            out[:, some] = got.mT.unflatten(1, (len(some), nx))
    return out * share
