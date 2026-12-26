"""A tensor that PyTorch's expandable segments map in pieces is one buffer to the kernels."""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

CODE = """
import torch
from spectramr_io.csm_espirit import espirit_maps
gen = torch.Generator().manual_seed(0)
kspace = torch.randn(1, 4, 256, 256, dtype=torch.complex64, generator=gen).cuda()
maps = espirit_maps(kspace)
print("SUM", float(maps.abs().sum()), torch.cuda.memory_stats()["segment.large_pool.peak"])
"""


def _run(conf: str) -> str:
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": conf}
    done = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return next(line for line in done.stdout.splitlines() if line.startswith("SUM")).split()[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_buffer_mapped_in_pieces_is_accepted_and_gives_the_same_maps():
    plain, pieces = (_run(f"expandable_segments:{on}") for on in (False, True))
    assert float(pieces) == pytest.approx(float(plain), rel=1e-6)
