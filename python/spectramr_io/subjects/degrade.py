"""``Degrade``: any degradation of the native tables as a transform, and :func:`degradations`, the
live list of them.

The voxel work, the draws and the history record are the Rust stage ``Degrade``
(``transforms::project::degrade``) on the CPU and its CUDA body on a device batch. The output
equals the direct native call (``degrade_into``, ``gpu_volume.degrade_volume``) at the recorded
``theta`` and ``seed``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from spectramr_io import _native as native
from spectramr_io.gpu import _torch_ranks_in_input_dtype
from spectramr_io.subjects.transform import IntensityTransform, NativeStage

Inputs = Mapping[str, Any]

# Axes that scale by a percentile rank it as the installed torch does, and the extension never
# imports torch to ask. Set here, so a copy unpickled in another process has it too.
if native.quantile_rank_rule() is None:
    native.set_quantile_rank_rule(_torch_ranks_in_input_dtype())


def degradations() -> dict[str, dict[str, dict[str, dict[str, tuple[str, ...]]]]]:
    """What :class:`Degrade` runs: ``{source: {axis: {mode: row}}}``.

    A row holds the ``options`` (``axis_kwargs``) and ``inputs`` the axis reads in that mode, and
    what it ``requires``: ``"complex"`` and ``"multicoil"`` of the image, ``"qmaps"`` of the
    inputs. An axis with no mode is one this build does not run. Read from the native tables.
    """
    out: dict[str, dict[str, dict[str, dict[str, tuple[str, ...]]]]] = {}
    for source, axis, mode, options, inputs, requires in native.degrade_served():
        modes = out.setdefault(source, {}).setdefault(axis, {})
        if mode is not None:
            modes[mode] = {
                "options": tuple(options),
                "inputs": tuple(inputs),
                "requires": tuple(requires),
            }
    return out


def _flat(inputs: Inputs) -> dict[str, Any]:
    """``inputs`` with a nested mapping (``qmaps``) as ``qmaps.<name>`` entries."""
    out: dict[str, Any] = {}
    for name, v in inputs.items():
        if isinstance(v, Mapping):
            out |= {f"{name}.{k}": x for k, x in v.items()}
        else:
            out[name] = v
    return out


def _array(name: str, v: Any) -> torch.Tensor:
    """The input ``v`` as a host tensor of a float or complex dtype the kernels read."""
    t = v if isinstance(v, torch.Tensor) else torch.as_tensor(np.asarray(v))
    if t.device.type != "cpu":
        raise TypeError(
            f"Degrade: input {name!r} is on {t.device}; the kernels plan from its values on the "
            "host, so give a CPU tensor or an array"
        )
    kept = (torch.float32, torch.float64, torch.complex64, torch.complex128)
    return (t if t.dtype in kept else t.double()).contiguous()


class Degrade(NativeStage, IntensityTransform):
    """Degrade each intensity image with ``axis`` at severity ``theta``.

    Args:
        axis: A name of :func:`degradations`.
        theta: Severity in ``[0, 1]``, or a ``(low, high)`` range one value per image and sample is
            drawn from. A mapping gives each image its own.
        phase_encode_axis: The image plane's phase-encode axis, ``-2`` (the first spatial axis)
            or ``-1`` (the second). The slices run along the third.
        source: The table ``axis`` is in: ``"physics_registry"``, ``"core_library"`` or
            ``"twin_native"``.
        mode: ``"slice"`` degrades each slice on its own; ``"multislice_2d"`` and ``"volume_3d"``
            degrade the image as one volume acquired that way.
        geometry: The volume's ``slice_thickness_mm``, ``slice_gap_mm``, ``slice_order``,
            ``line_order``, ``b0_axis`` and ``voxel_mm`` ``(slice, phase, read)``, which comes from
            the image's affine when left out. Volume modes only.
        axis_kwargs: The axis's own options.
        inputs: What the axis reads besides the image, by name: the name of an image of the
            subject on the same grid, an array in the kernels' layout, or ``None`` for an input
            stated absent. A mapping nests (``{"qmaps": {"t1": "t1_map"}}``). An image named here
            is not degraded itself.
        seed: The kernels' seed, or one per image. By default each image draws its own from the
            sample's stream; the history entry then holds the ``theta`` and ``seed`` applied.

    An image is complex64, or a float32 magnitude; the output has its dtype. On a CUDA device an
    image named in ``inputs`` must reach this transform as it was loaded, because the kernels
    plan from its values on the host: put ``Degrade`` before a transform that changes that image,
    or give the values as an array.
    """

    _plane_stage = "Degrade"

    def __init__(
        self,
        axis: str,
        theta: float | Sequence[float] | Mapping[str, float],
        *,
        phase_encode_axis: int,
        source: str = "physics_registry",
        mode: str = "slice",
        geometry: Mapping[str, Any] | None = None,
        axis_kwargs: Mapping[str, Any] | None = None,
        inputs: Inputs | None = None,
        seed: int | Mapping[str, int] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.axis = axis
        self.theta = theta
        self.phase_encode_axis = phase_encode_axis
        self.source = source
        self.mode = mode
        self.geometry = dict(geometry or {})
        self.axis_kwargs = dict(axis_kwargs or {})
        self.inputs = dict(inputs or {})
        self.seed = seed
        self.args_names = [
            "axis", "theta", "phase_encode_axis", "source", "mode", "geometry", "axis_kwargs",
            "inputs", "seed",
        ]  # fmt: skip
        flat = _flat(self.inputs)
        self._images = {k: v for k, v in flat.items() if isinstance(v, str)}
        self._absent = [k for k, v in flat.items() if v is None]
        self._arrays = {
            k: _array(k, v) for k, v in flat.items() if k not in self._images and v is not None
        }
        # The stage writes the entry itself when it draws.
        self._plane_records_history = seed is not None
        native.plane_project_check("Degrade", self._declared())

    def _declared(self) -> dict[str, object]:
        """The stage's options but the arrays."""
        return {
            "source": self.source,
            "axis": self.axis,
            "theta": self.theta,
            "seed": self.seed,
            "phase_encode_axis": self.phase_encode_axis,
            "mode": self.mode,
            "geometry": self.geometry,
            "axis_kwargs": self.axis_kwargs,
            "images": self._images,
            "absent": self._absent,
            "input_names": list(self._arrays),
            "record": self.parse_input and self.seed is None,
            **self._plane_select(),
        }

    def _plane_options(self) -> dict[str, object]:
        return {**self._declared(), "input_arrays": list(self._arrays.values())}
