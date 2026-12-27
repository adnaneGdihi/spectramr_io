"""The documented entry points: ``load`` a file of any supported format, ``save`` an array.

``load`` picks the reader from the file suffix (or ``format=``) and returns a :class:`Volume`,
which unpacks like the ``(array, attrs)`` pair every ``read_<format>`` returns. The per-format
functions stay available as ``spectramr_io.read_<format>`` for options this layer does not name;
pass those through ``**options``.

>>> import spectramr_io as sio
>>> vol = sio.load("scan.nii.gz")                 # doctest: +SKIP
>>> array, attrs = vol                            # doctest: +SKIP
>>> sio.save("scan.npy", array)                   # doctest: +SKIP
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from spectramr_io import _native

__all__ = ["FORMATS_READ", "FORMATS_WRITE", "Volume", "detect_format", "load", "save"]


class Volume(NamedTuple):
    """What a reader returns: the array, and the file's metadata (``source_format``,
    ``disk_dtype``, ``shape_on_disk`` and the format's own fields)."""

    array: np.ndarray
    attrs: dict[str, Any]


# format -> (compiled reader, name of its "which one inside the file" argument or None)
_READERS: dict[str, tuple[str, str | None]] = {
    "npy": ("read_npy", "key"),
    "nifti": ("read_nifti", None),
    "dicom": ("read_dicom", "volume"),
    "hdf5": ("read_hdf5", "dataset"),
    "ismrmrd": ("read_ismrmrd", "group"),
    "mat": ("read_mat", "key"),
    "nrrd": ("read_nrrd", None),
    "metaimage": ("read_metaimage", None),
    "gipl": ("read_gipl", None),
    "cfl": ("read_cfl", None),
    "pt": ("read_pt", "key"),
    "png": ("read_png", None),
    "jpeg": ("read_jpeg", None),
    "twix": ("read_twix", "key"),
    "bruker": ("read_bruker", "key"),
    "bruker_2dseq": ("read_bruker_2dseq", None),
    "philips": ("read_philips", "key"),
    "parrec": ("read_parrec", None),
    "ge": ("read_ge", None),
}
# Longest suffix first. `.h5` is HDF5; an ISMRMRD file has the same suffix, so ask for it by name.
_SUFFIXES: dict[str, str] = {
    ".nii.gz": "nifti",
    ".gipl.gz": "gipl",
    ".nii": "nifti",
    ".npy": "npy",
    ".npz": "npy",
    ".dcm": "dicom",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
    ".ismrmrd": "ismrmrd",
    ".mat": "mat",
    ".nrrd": "nrrd",
    ".nhdr": "nrrd",
    ".mha": "metaimage",
    ".mhd": "metaimage",
    ".gipl": "gipl",
    ".cfl": "cfl",
    ".pt": "pt",
    ".pth": "pt",
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".dat": "twix",
    ".list": "philips",
    ".data": "philips",
    ".par": "parrec",
    ".rec": "parrec",
    ".7": "ge",
}
_WRITE_SUFFIXES: dict[str, str] = {
    ".nii.gz": "nifti",
    ".nii": "nifti",
    ".npy": "npy",
    ".npz": "npz",
    ".png": "png",
    ".webp": "webp",
    ".dcm": "dicom",
}

FORMATS_READ: tuple[str, ...] = tuple(_READERS)
FORMATS_WRITE: tuple[str, ...] = ("nifti", "npy", "npz", "png", "webp", "dicom")


def _paravision(p: str) -> str | None:
    """The format of a Bruker ParaVision path: its files have fixed names and no suffix."""
    if os.path.isdir(p):
        return "bruker" if os.path.isfile(os.path.join(p, "acqp")) else None
    name = os.path.basename(p)
    if name == "2dseq":
        return "bruker_2dseq"
    return "bruker" if name == "fid" or name.startswith("rawdata.job") else None


def detect_format(path: str | os.PathLike[str], *, writing: bool = False) -> str:
    """The format a path's suffix names. A directory is a DICOM series, or a Bruker experiment when
    it holds an ``acqp`` file; ``fid``, ``rawdata.job0`` and ``2dseq`` are Bruker files. Raises on
    anything else."""
    p = os.fspath(path)
    table = _WRITE_SUFFIXES if writing else _SUFFIXES
    if not writing:
        if fmt := _paravision(p):
            return fmt
        if os.path.isdir(p):
            return "dicom"
    low = p.lower()
    for suffix, fmt in table.items():
        if low.endswith(suffix):
            return fmt
    known = ", ".join(sorted(set(table)))
    raise ValueError(
        f"cannot tell the format of {p!r} from its suffix; pass format=. Known: {known}"
    )


def load(
    path: str | os.PathLike[str],
    *,
    format: str | None = None,
    key: str | None = None,
    selector: Any = None,
    **options: Any,
) -> Volume:
    """Read ``path`` into a :class:`Volume`.

    ``format`` overrides the suffix (one of :data:`FORMATS_READ`). ``key`` names the member of a
    container: an ``.npz`` array, an HDF5 dataset, an ISMRMRD group, a ``.mat`` variable, a
    ``.pt`` entry, a TWIX measurement, or one volume of a DICOM folder that holds several
    (:func:`spectramr_io.read.list_dicom` names them); formats without members raise on it.
    ``selector`` is a
    ``.pt`` entry, a TWIX measurement or a raw file of a Bruker experiment;
    formats without members raise on it. ``selector`` is a
    ``.pt`` entry, a TWIX measurement, a raw file of a Bruker experiment or a Philips vector
    type; formats without members raise on it. ``selector`` is a
    NumPy basic index applied while reading, so a slice reads only its bytes. ``options`` go to
    the per-format reader unchanged (``dtype`` for NIfTI, ``float_dtype`` for DICOM, ...).
    """
    p = os.fspath(path)
    fmt = format if format is not None else detect_format(p)
    if fmt not in _READERS:
        raise ValueError(f"unknown format {fmt!r}; known: {', '.join(FORMATS_READ)}")
    fn, key_arg = _READERS[fmt]
    kwargs: dict[str, Any] = dict(options)
    if key is not None:
        if key_arg is None:
            raise ValueError(f"format {fmt!r} has no members, so key={key!r} does not apply")
        kwargs[key_arg] = key
    if selector is not None:
        kwargs["selector"] = selector
    array, attrs = getattr(_native, fn)(p, **kwargs)
    return Volume(array, attrs)


def save(
    path: str | os.PathLike[str],
    array: Any,
    *,
    format: str | None = None,
    **options: Any,
) -> None:
    """Write ``array`` to ``path``; the format comes from the suffix unless ``format`` is given.

    ``npy`` and ``png``/``webp`` take one array (``png``/``webp`` options are those of
    :func:`spectramr_io.write.write_image`). ``npz`` takes a mapping of names to arrays and
    ``compressed=``. ``nifti`` needs ``affine=`` (4x4) and also takes ``zooms``, ``units``,
    ``recipe``, ``vector``, ``threads`` and ``pair``; ``.nii.gz`` is gzipped (``gzip_level``, default 1).
    ``dicom`` writes a new folder of MR images, or one slice to a ``.dcm`` file; it needs
    ``affine=`` in the convention ``load`` returns for DICOM and takes the options of
    :func:`spectramr_io.write.write_dicom`, which also reports the quantisation error. Name it with
    ``format="dicom"`` for a folder.
    """
    p = os.fspath(path)
    fmt = format if format is not None else detect_format(p, writing=True)
    if fmt not in FORMATS_WRITE:
        raise ValueError(f"cannot write format {fmt!r}; known: {', '.join(FORMATS_WRITE)}")
    if fmt == "npy":
        if options:
            raise ValueError(f"npy takes no options, got {sorted(options)}")
        _native.write_npy(p, array)
    elif fmt == "npz":
        if not isinstance(array, Mapping):
            raise TypeError("npz takes a mapping of names to arrays")
        _native.write_npz(p, dict(array), **options)
    elif fmt == "nifti":
        if "affine" not in options:
            raise ValueError("nifti needs affine= (a 4x4 voxel-to-world matrix)")
        # The core gzips only when asked for a level; the suffix has to agree with that.
        zipped = p.lower().endswith(".gz")
        if zipped and options.get("gzip_level") is None:
            options["gzip_level"] = 1
        elif not zipped and options.get("gzip_level") is not None:
            raise ValueError(f"gzip_level contradicts the suffix of {p!r}; use .nii.gz")
        _native.write_nifti(p, array, **options)
    elif fmt == "dicom":
        if "affine" not in options:
            raise ValueError("dicom needs affine= (a 4x4 (row, column, slice) to LPS matrix)")
        _native.write_dicom(p, array, **options)
    else:
        from spectramr_io.write import write_image

        write_image(p, array, format=fmt, **options)
