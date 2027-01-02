"""The scan parameters (TR, TE and TI in ms, FA in degrees, B0 in T) a scan's files state.

One reader per source: the BIDS sidecar, the DICOM elements, the attributes of an HDF5 file and the
ISMRMRD header. :func:`coalesce` fills what a file does not state from defaults.
"""

from __future__ import annotations

import functools
import json
import logging
import math
from collections.abc import Callable
from enum import IntEnum
from pathlib import Path
from typing import Any

from spectramr_io import _native as native

__all__ = [
    "ACQUISITION_SOURCES",
    "FieldStatus",
    "MissingAcquisitionMetadata",
    "coalesce",
    "read_metadata",
    "sidecar_stem",
]

logger = logging.getLogger(__name__)


class MissingAcquisitionMetadata(KeyError):  # noqa: N818
    """Raised in strict mode when a required metadata field is missing."""


class FieldStatus(IntEnum):
    """Where an acquisition value came from; an int so the batch collates it."""

    MISSING = 0
    DEFAULT = 1
    MEASURED = 2


_BIDS_KEYMAP: dict[str, str] = {
    "EchoTime": "TE",
    "RepetitionTime": "TR",
    "InversionTime": "TI",
    "FlipAngle": "FA",
    "MagneticFieldStrength": "B0",
    "DiffusionBValue": "b_value",
}

_DICOM_KEYMAP: dict[str, str] = {
    "TE": "(0018,0081)",
    "TR": "(0018,0080)",
    "TI": "(0018,0082)",
    "FA": "(0018,1314)",
    "B0": "(0018,0087)",
}

#: ISMRMRD header field -> name. TE, TR and TI are already ms, and the first echo's is read.
_ISMRMRD_KEYMAP: dict[str, str] = {
    "TE": "TE",
    "TR": "TR",
    "TI": "TI",
    "flip_angle_deg": "FA",
    "system_field_strength_T": "B0",
}


def _from_bids_json(path: Path) -> dict[str, float]:
    """A BIDS sidecar; it states TE, TR and TI in seconds."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, float] = {}
    for bids_key, name in _BIDS_KEYMAP.items():
        if bids_key in raw:
            seconds = name in ("TE", "TR", "TI")
            out[name] = float(raw[bids_key]) * (1000.0 if seconds else 1.0)
    return out


def sidecar_stem(name: str, suffixes: tuple[str, ...]) -> str:
    """``name`` without the first of ``suffixes`` it ends with."""
    return next((name.removesuffix(s) for s in suffixes if name.endswith(s)), name)


def _from_bids_sidecar(image_path: Path) -> dict[str, float]:
    """The sibling ``.json`` of an image, ``.nii``/``.nii.gz``/``.h5``/``.npy`` stripped first."""
    stem = sidecar_stem(image_path.name, (".nii.gz", ".nii", ".h5", ".npy"))
    sidecar = image_path.with_name(f"{stem}.json")
    return _from_bids_json(sidecar) if sidecar.exists() else {}


def _numbers(values: dict[str, Any], keymap: dict[str, str]) -> dict[str, float]:
    """``{name: float(values[key])}`` of the entries that are numbers."""
    out: dict[str, float] = {}
    for name, key in keymap.items():
        if key not in values:
            continue
        try:
            out[name] = float(values[key])
        except (TypeError, ValueError):
            continue
    return out


def _from_dicom(path: Path) -> dict[str, float]:
    """One DICOM file; the parameters are taken to be constant over its series."""
    return _numbers(
        native.dicom_elements(str(path), list(_DICOM_KEYMAP.values()), False), _DICOM_KEYMAP
    )


def _from_h5_attrs(path: Path) -> dict[str, float]:
    """Root attributes ``TE``, ``TR``, ``TI``, ``FA`` and ``B0`` of an HDF5 file (fastMRI)."""
    return _numbers(native.hdf5_attrs(str(path), "/", False), {k: k for k in _DICOM_KEYMAP})


@functools.lru_cache(maxsize=4096)
def _from_ismrmrd_header(path_str: str) -> tuple[tuple[str, float], ...]:
    """Header values of one file, cached so each sample does not reopen it."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"H5 file not found: {path}")
    try:
        raw = native.hdf5_string(path_str, "ismrmrd_header")
    except KeyError:
        return ()
    header = native.ismrmrd_header(raw.decode())
    values = []
    for key, name in _ISMRMRD_KEYMAP.items():
        value = header[key]
        if isinstance(value, list | tuple):
            value = value[0] if value else None
        if isinstance(value, float):
            values.append((name, value))
    return tuple(values)


_FILE_READERS: dict[str, Callable[[Path], dict[str, float]]] = {
    "bids_json": _from_bids_sidecar,
    "dicom": _from_dicom,
    "h5_attrs": _from_h5_attrs,
    "ismrmrd_header": lambda path: dict(_from_ismrmrd_header(str(path))),
}

#: ``yaml_inline`` reads no file: every value is a default.
ACQUISITION_SOURCES: tuple[str, ...] = (*_FILE_READERS, "yaml_inline")


def read_metadata(source: str, image_path: Path | None, defaults: dict[str, Any]) -> dict[str, Any]:
    """What ``source`` states about ``image_path``; the ``defaults`` themselves for ``yaml_inline``."""
    if source not in ACQUISITION_SOURCES:
        raise ValueError(f"Unknown acquisition metadata source: {source}")
    if source == "yaml_inline":
        return dict(defaults)
    if image_path is None:
        raise MissingAcquisitionMetadata(
            f"acquisition metadata source {source!r} reads a file, but this subject carries no "
            "path (neither source_path nor an image path); the defaults would stand in for it."
        )
    return _FILE_READERS[source](image_path)


def coalesce(
    parsed: dict[str, Any],
    defaults: dict[str, Any],
    fields: list[str],
    strict: bool,
    subject_id: str | None,
    status: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Each of ``fields`` from ``parsed``, else ``defaults``, else NaN, or an error with ``strict``.

    ``status``, when given, receives each field's :class:`FieldStatus`.
    """
    out: dict[str, Any] = {}
    status = {} if status is None else status
    for field in fields:
        status[field] = FieldStatus.MISSING
        value = parsed.get(field)
        if value is not None:
            out[field] = value
            # A NaN stored in the file states nothing.
            if not (isinstance(value, float) and math.isnan(value)):
                status[field] = FieldStatus.MEASURED
        elif field in defaults:
            out[field] = defaults[field]
            status[field] = FieldStatus.DEFAULT
        else:
            if strict:
                raise MissingAcquisitionMetadata(
                    f"Required acquisition-metadata field '{field}' is missing for subject "
                    f"'{subject_id}' and no default was provided. Set strict=False to fall back to "
                    "NaN, or add the field to defaults."
                )
            logger.warning(
                "Missing acquisition metadata field '%s' for subject '%s'; "
                "falling back to NaN (strict=False).",
                field,
                subject_id,
            )
            out[field] = math.nan
    return out
