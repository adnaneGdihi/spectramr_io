"""Plain ``torch.utils.data`` datasets over :func:`spectramr_io.load`: whole files or single slices."""

from __future__ import annotations

import os
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spectramr_io import _native
from spectramr_io.api import detect_format, load
from spectramr_io.reorient import c_contiguous

__all__ = ["SliceDataset", "VolumeDataset"]

Item = str | os.PathLike[str] | Mapping[str, str | os.PathLike[str]]


def _named(item: Item) -> dict[str, str]:
    """``{name: path}`` of one item; a bare path is named ``image``."""
    pairs = item.items() if isinstance(item, Mapping) else [("image", item)]
    return {name: os.fspath(path) for name, path in pairs}


def _tensor(path: str, **options: Any) -> torch.Tensor:
    return torch.from_numpy(c_contiguous(load(path, **options).array))


class VolumeDataset(Dataset):
    """One item per entry of ``items``: a dict of tensors read whole.

    ``items`` holds paths, or ``{"image": path, "label": path}`` mappings for paired files.
    ``transform`` takes and returns the dict. ``load_options`` go to :func:`spectramr_io.load`.
    """

    def __init__(
        self,
        items: Sequence[Item],
        transform: Callable[[dict[str, Any]], Any] | None = None,
        **load_options: Any,
    ) -> None:
        self.items = [_named(item) for item in items]
        if not self.items:
            raise ValueError("VolumeDataset: items is empty")
        self.transform, self.load_options = transform, load_options

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Any:
        sample = {name: _tensor(p, **self.load_options) for name, p in self.items[index].items()}
        return sample if self.transform is None else self.transform(sample)


def _shape(path: str, key: str | None, format: str | None) -> tuple[int, ...]:
    """The array shape from the file's header; no voxel is read."""
    fmt = format or detect_format(path)
    if fmt == "nifti":
        return tuple(_native.read_nifti_header(path)["shape_on_disk"])
    if fmt == "hdf5":
        if key is None:
            raise ValueError(f"SliceDataset: name the HDF5 dataset of {path!r} with key=")
        return tuple(_native.hdf5_info(path, key)["shape"])
    if fmt == "npy" and path.lower().endswith(".npy"):
        return np.load(path, mmap_mode="r").shape
    raise ValueError(
        f"SliceDataset cannot read the shape of a {fmt!r} file ({path}) from its header; "
        "supported: .npy, NIfTI and HDF5"
    )


class SliceDataset(Dataset):
    """One item per index along ``axis`` of every file; only that slice's bytes are read.

    NIfTI stores the first axis fastest, so its slices are quickest along ``axis=2``; ``.npy``
    (C order) is quickest along ``axis=0``.

    ``items`` are as for :class:`VolumeDataset`; the files of one item must agree in length along
    ``axis``. ``.npy``, NIfTI and HDF5 (with ``key=``) are supported.
    """

    def __init__(
        self,
        items: Sequence[Item],
        axis: int = 0,
        transform: Callable[[dict[str, Any]], Any] | None = None,
        *,
        key: str | None = None,
        format: str | None = None,
    ) -> None:
        self.items = [_named(item) for item in items]
        if not self.items:
            raise ValueError("SliceDataset: items is empty")
        self.axis, self.transform, self.key, self.format = axis, transform, key, format
        counts = []
        for item in self.items:
            shapes = {p: _shape(p, key, format) for p in item.values()}
            lengths = {s[axis] for s in shapes.values()}
            if len(lengths) != 1:
                raise ValueError(f"SliceDataset: files differ along axis {axis}: {shapes}")
            counts.append(lengths.pop())
        self._ends = list(accumulate(counts))

    def __len__(self) -> int:
        return self._ends[-1]

    def __getitem__(self, index: int) -> Any:
        if not -len(self) <= index < len(self):
            raise IndexError(f"SliceDataset: index {index} out of range for {len(self)} slices")
        index %= len(self)
        which = bisect_right(self._ends, index)
        position = index - (self._ends[which - 1] if which else 0)
        selector = (
            (slice(None),) * self.axis + (position,)
            if self.axis >= 0
            else (Ellipsis, position) + (slice(None),) * (-self.axis - 1)
        )
        sample = {
            name: _tensor(p, key=self.key, format=self.format, selector=selector)
            for name, p in self.items[which].items()
        }
        return sample if self.transform is None else self.transform(sample)
