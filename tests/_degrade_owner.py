"""spectraMR's degradation binders, rebuilt over its current simulators for the reference tests.

spectraMR dropped ``sim2rank_sources`` once the native table served every axis; the simulators it
bound (``DEGRADATION_REGISTRY``, ``DEGRADATION_LIBRARY``, ``DigitalTwinSimulator``) are still its
own, so the native kernels stay checked against live Python code.
"""

from __future__ import annotations

import contextlib
import inspect

import torch
from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.registry import (
    DEGRADATION_REGISTRY,
    derive_axis_seed,
)
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS

#: The twin's constructor kwargs its source sets itself; ``axis_kwargs`` may set any other.
OWNED = frozenset(
    {
        "im_size", "marker_type", "progressive_degradations", "degradation_ranges",
        "degradation_schedule", "degradation_schedules", "severity_axes", "mask_axis",
        "phase_encode_axis", "scanner_profile", "arm_name", *_NATIVE_STAGE_FLAGS.values(),
    }
)  # fmt: skip


@contextlib.contextmanager
def torch_twin():
    """The twin on its own torch stages. Its forward asks for this library's kernels first, which
    would compare them with themselves."""
    from spectramr.infrastructure.physics.digital_twin import forward_pass

    route, forward_pass.native_forward = forward_pass.native_forward, lambda *_a, **_k: None
    try:
        yield
    finally:
        forward_pass.native_forward = route


def library():
    from spectramr.core.metrics.meta_evaluation.simulator import DEGRADATION_LIBRARY

    return DEGRADATION_LIBRARY


def axes(source: str) -> list[str]:
    """The names ``source`` offers, in its owner's order."""
    return {
        "physics_registry": lambda: list(DEGRADATION_REGISTRY),
        "core_library": lambda: list(library()),
        "twin_native": lambda: sorted(NATIVE_DEGRADATION_AXES),
    }[source]()


def no_slice_reason(axis: str) -> str:
    """Why registry axis ``axis`` does not run slice by slice."""
    spec = DEGRADATION_REGISTRY[axis]
    detail = spec.unsupported_detail.get(AcquisitionMode.SLICE_2D, "")
    return (
        f"axis {axis!r} has no 2-D slice implementation (supported: "
        f"{sorted(m.value for m in spec.supported_modes)}); this transform degrades each "
        f"slice independently" + (f": {detail}" if detail else ".")
    )


def bind_options(axis: str, **options) -> None:
    """``options`` against the live kernel's own signature."""
    impl = DEGRADATION_REGISTRY[axis].implementations[AcquisitionMode.SLICE_2D]
    inspect.signature(impl.kernel).bind_partial(**options)


def registry_axis(axis: str, x: torch.Tensor, theta: float, master: int, **options):
    """Registry axis ``axis`` on the slices ``x``."""
    from spectramr.infrastructure.physics.degradations.apply_axis import apply_registry_axis

    geometry = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)
    return apply_registry_axis(axis, x, theta, master, geometry=geometry, **options)


def core_axis(axis: str, x: torch.Tensor, theta: float, master: int) -> torch.Tensor:
    """Core library operation ``axis`` on the slices ``x``."""
    from spectramr.core.seeding import generator_from_seed

    seed = derive_axis_seed(master, f"core_library/{axis}")
    return library()[axis](x, theta, generator_from_seed(seed))


def twin_stage(axis: str, x: torch.Tensor, theta: float, master: int) -> torch.Tensor:
    """The twin's stage ``axis`` alone on the slices ``x``, seeded as the native call seeds it."""
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    if axis in _NATIVE_STAGE_FLAGS:
        flags[_NATIVE_STAGE_FLAGS[axis]] = True
    twin = DigitalTwinSimulator(
        im_size=tuple(x.shape[-2:]), marker_type="none", progressive_degradations=[axis],
        degradation_ranges={axis: (0.0, 1.0)}, mask_axis="phase", phase_encode_axis=-2, **flags,
    )  # fmt: skip
    with torch_twin(), twin.isolated(axis):
        seed = derive_axis_seed(master, f"twin_native/{axis}")
        return twin(x, corruption_factor=theta, degradation_only=True, seed=seed)[0]
