"""A loader worker reads its next volume into the buffer of the last one (``sample/array/spare.rs``):
every item equals the same item read alone, where no buffer is reused."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
plane = pytest.importorskip("spectramr_io.subjects.loader")
universal = pytest.importorskip("spectramr.data.plane.datasets.universal")

SHAPE = (6, 4, 128, 96)  # complex64: 2.3 MB, above the size a worker keeps


def _volume(path: Path, seed: int, storage: str) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    shape = (SHAPE[0] - 1, *SHAPE[1:]) if storage == "shorter" else SHAPE
    k = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    with h5py.File(path, "w") as f:
        if storage == "contiguous":
            f["kspace"] = k
        elif storage == "partial":  # chunks past the third slice were never written: all zero
            d = f.create_dataset("kspace", SHAPE, "c8", chunks=(1, *SHAPE[1:]), compression="gzip")
            d[:3] = k[:3]
        elif storage == "coarse":  # no chunk is one window of the output
            f.create_dataset("kspace", data=k, chunks=(4, 3, 50, 41), compression="gzip")
        else:
            f.create_dataset("kspace", data=k, chunks=(1, *SHAPE[1:]), compression="gzip")
    return {"primary_path": str(path)}


@pytest.mark.parametrize("mode", ["none", "flatten", "rss_image"])
def test_items_of_a_reusing_worker_equal_items_read_alone(tmp_path: Path, mode: str) -> None:
    kinds = ["whole", "partial", "whole", "shorter", "coarse", "contiguous", "partial", "whole"]
    index = [_volume(tmp_path / f"{i}.h5", i, kind) for i, kind in enumerate(kinds)]
    data = universal.UniversalMRIDataset(index, coil_processing_mode=mode)
    alone = [data[i]["kspace"].data.clone() for i in range(len(index))]
    loader = plane.SubjectsLoader(data, batch_size=1, num_workers=1, collate_fn=lambda items: items)
    for _ in range(2):
        held = [item["kspace"].data for [item] in loader]  # all alive at once: none shares a buffer
        assert len(held) == len(alone)
        for got, want in zip(held, alone, strict=True):
            assert got.dtype == want.dtype and torch.equal(got, want)
