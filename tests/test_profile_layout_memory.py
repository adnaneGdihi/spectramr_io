"""The device footprint ``profile/stage_cuda_layout.py`` checks before it copies a case in.

At B=32 on ``(8, 256, 256, 96)`` complex64 the coil cases hold 12 GiB in and 12 GiB out, which a
16 GB P100 cannot; the script skips them instead of running out of memory.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profile"))
import stage_cuda_layout as layout

GIB = 2**30
SHAPE = (256, 256, 96)
VOX = 256 * 256 * 96


def _need(name, b):
    _, kind, tc = layout.cases(*SHAPE)[name]
    c, dtype = {"c": (layout.C, torch.complex64), "u8": (1, torch.uint8)}.get(
        kind, (1, torch.float32)
    )
    return layout.footprint(torch.empty((b, c, *SHAPE), dtype=dtype, device="meta"), tc)


@pytest.mark.parametrize("name", ["ComplexToRealTransform", "CoilSubset"])
def test_coil_cases_at_b32_need_24_gib(name):
    assert _need(name, 32) == 24 * GIB
    assert _need(name, 8) == 6 * GIB


def test_footprint_counts_input_and_output_bytes():
    assert _need("FixedScale", 32) == 32 * VOX * (1 + 4)
    assert _need("Crop", 32) == 32 * 4 * (VOX + 192 * 192 * 88)
    assert _need("Pad", 32) == 32 * 4 * (VOX + 272 * 272 * 100)
    assert _need("SlabToChannel", 32) == 2 * 32 * 4 * VOX
