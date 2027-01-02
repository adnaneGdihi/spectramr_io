"""``BundleMultiEcho``: the echoes of one scan, a NIfTI file each, as the channels of ``input``.

The class reads the files the subject names under ``sibling_echo_paths``; the cast, the stack,
``n_echoes`` and the TE check are the Rust stage ``transforms::project::multi_echo``. In a chain
it is a Python step (the reads are per subject). Not served: a scaled file under a float64
``compute`` (the reader scales in float32, nibabel's ``get_fdata`` in float64), refused by name.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import torch

from spectramr_io import _native as native
from spectramr_io.subjects.subject import Subject
from spectramr_io.subjects.transform import Transform

__all__ = ["BundleMultiEcho"]


class _StackEchoes(Transform):
    """The stage that stacks the read echoes (not a transform of its own)."""

    _plane_stage = "BundleMultiEcho"

    def apply_transform(self, subject: Subject) -> Subject:
        raise TypeError("_StackEchoes runs only through BundleMultiEcho")


_STACK = _StackEchoes()


def _read_echo(path: Path, compute: torch.dtype) -> torch.Tensor:
    """The file's volume as a C array of the reversed shape, the layout the stage takes."""
    if not path.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    array, meta = native.read_nifti(str(path))
    if meta["scaling_applied"] and compute != torch.float32:
        raise ValueError(
            f"BundleMultiEcho: {path} is scaled (scl_slope/scl_inter) and the compute "
            f"dtype is {compute}; the native reader scales in float32, so a float64 "
            "compute of a scaled echo is not served"
        )
    # The reader returns Fortran order, whose transpose is a C array without a copy.
    return torch.from_numpy(array.T).contiguous()


class BundleMultiEcho(Transform):
    """``complex_channels``: an echo is two channels, its real and its imaginary part.
    ``compute``: the dtype of the stack, float32 or float64."""

    def __init__(
        self,
        echo_axis_in: int = 3,
        validate_metadata: bool = True,
        complex_channels: bool = False,
        *,
        compute: torch.dtype = torch.float32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if compute not in (torch.float32, torch.float64):
            raise ValueError(f"BundleMultiEcho: compute is float32 or float64, got {compute}")
        self.echo_axis_in = echo_axis_in
        self.validate_metadata = validate_metadata
        self.complex_channels = complex_channels
        self.compute = compute

    def _compute_dtype(self) -> torch.dtype:
        """Read at each call, so a subclass may take the dtype from a setting of the process."""
        return self.compute

    def apply_transform(self, subject: Subject) -> Subject:
        compute = self._compute_dtype()
        paths = subject.get("sibling_echo_paths")
        listed = paths if isinstance(paths, (list, tuple)) else ()
        metadata = subject.get("acquisition_metadata")
        te = metadata.get("TE") if isinstance(metadata, dict) else None
        per_echo = 2 if self.complex_channels else 1
        overrides = {
            "echoes": [_read_echo(Path(str(path)), compute) for path in listed],
            "compute": str(compute).removeprefix("torch."),
            "te_len": per_echo * len(te) if isinstance(te, list) else None,
            "validate": self.validate_metadata,
        }
        out = native.plane_stage_apply(_STACK, subject, overrides)
        if "n_echoes" in out:
            out["n_echoes"] //= per_echo
        return out
