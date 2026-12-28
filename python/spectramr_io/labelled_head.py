"""A labelled volume of your own as a patient: the slices that every operation on tissue maps takes, and the
field that its air makes. SIMULATED values on the caller's shapes.

This library holds no atlas and fetches none. The caller supplies an integer volume, its voxel size, the
direction of its axes and the name of every label; whether an atlas or a scan may be used so, and what must be
cited with it, is for the caller to check with its licence and its consent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.measured_labels import class_values
from spectramr_io.patient_susceptibility import (
    B0,
    GAMMA,
    _signals,
    _terms,
    susceptibility_field,
    susceptibility_of,
)
from spectramr_io.patient_twin import LESION_LABELS
from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import TissueMaps

__all__ = ["maps_b0", "patient_from_labels"]

#: The two ends of each axis of the patient, and which of them the twin's index runs towards.
_AXES = {"S": (0, 1), "I": (0, -1), "P": (1, 1), "A": (1, -1), "L": (2, 1), "R": (2, -1)}
#: Labels that give no signal.
_VOID = ("background", "gas", "bone")
_QUANTITIES = ("t1", "t2", "pd", "adc")
#: What lies inside the skull: its extent is that of the brain in the record.
_INSIDE = ("csf", "cortical_grey", "deep_grey", "white_matter", "ventricle", "cerebellum_brainstem")


def _turned(labels: Any, spacing: Sequence[float], axes: str) -> tuple[Any, list[float]]:
    """``labels`` and its spacing with the axes ``(z, y, x)`` running to S, P and L."""
    ends = [_AXES.get(c) for c in axes]
    if len(axes) != 3 or None in ends or {e[0] for e in ends if e} != {0, 1, 2}:
        raise ValueError(
            "axes says where the three indices run, one letter each of S or I, P or A, L or R, such as "
            f"'SPL'; got {axes!r}"
        )
    known = [e for e in ends if e is not None]
    order = [next(i for i, e in enumerate(known) if e[0] == want) for want in range(3)]
    flips = [i for i, at in enumerate(order) if known[at][1] < 0]
    return labels.permute(order).flip(flips), [float(spacing[i]) for i in order]


def _centred(labels: Any, inside: Any, empty: int) -> tuple[Any, int]:
    """``labels`` padded in plane so that the middle of ``inside`` is the middle of the image, and the
    index of its middle slice."""
    import torch

    pads: list[int] = []
    middle = 0
    for axis in (2, 1, 0):
        rest = tuple(a for a in range(3) if a != axis)
        at = inside.any(rest[1]).any(rest[0]).nonzero()
        low, high = int(at[0]), int(at[-1])
        if axis == 0:
            middle = (low + high + 1) // 2
            continue
        n, c = labels.shape[axis], (low + high + 1) // 2
        half = max(c, n - c)
        pads += [half - c, half - (n - c)]
    return torch.nn.functional.pad(labels, pads, value=empty), middle


def patient_from_labels(
    labels: Any,
    names: Mapping[int, str],
    *,
    spacing_mm: tuple[float, float, float],
    field_t: float,
    axes: str = "SPL",
    anatomy: str = "brain",
    values: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[TissueMaps, ...]:
    """The slices of the integer volume ``labels``, inferior first, as ``patient_volume.render_volume`` gives
    them, on the tensor's device.

    ``names`` maps every integer in the volume to a label of the patient twin (``"csf"``, ``"white_matter"``,
    ``"gas"``, ``"tumour_core"`` ...). ``axes`` says towards which side of the patient the three indices
    run, and ``spacing_mm`` is the voxel size in the same order. T1, T2, PD and ADC are those of
    :func:`~spectramr_io.measured_labels.class_values`; ``values`` ``{name: {"t1", "t2" (ms), "pd", "adc"
    (mm^2/s)}}`` replaces them, and must
    give all four for a label without a row of its own, such as a stroke. The image is padded so that the brain lies at its centre, and height 0 is
    the middle of the brain. One value per tissue: there is no patient-to-patient spread."""
    import torch

    from spectramr_io import _native

    if not isinstance(labels, torch.Tensor) or labels.ndim != 3 or labels.is_floating_point():
        raise ValueError("patient_from_labels: labels must be an integer tensor of three axes")
    if len(spacing_mm) != 3 or not all(math.isfinite(v) and v > 0 for v in spacing_mm):
        raise ValueError(f"spacing_mm must hold three positive sizes, got {spacing_mm}")
    known = tuple(_native.patient_labels())
    if wrong := sorted({n for n in names.values() if n not in known}):
        raise ValueError(f"patient_from_labels: no label {wrong} in the twin; known: {known}")
    found = [int(v) for v in torch.unique(labels).tolist()]
    if missing := [v for v in found if v not in names]:
        raise ValueError(f"patient_from_labels: names has no entry for the labels {missing}")
    turned, spacing = _turned(labels, spacing_mm, axes)
    index = torch.zeros_like(turned, dtype=torch.uint8)
    for value in found:
        index[turned == value] = known.index(names[value])
    here = {names[v] for v in found}
    inside = _mask(index, known, _INSIDE)
    if not bool(inside.any()):
        inside = index != known.index("background")
        if not bool(inside.any()):
            raise ValueError("patient_from_labels: the volume holds background alone")
    index, middle = _centred(index, inside, known.index("background"))
    inside = _mask(index, known, _INSIDE)

    table = torch.zeros((4, len(known)), dtype=torch.float32)
    table[:2] = 1.0
    known_adc = True
    for name in sorted(here - set(_VOID)):
        given = (values or {}).get(name, {})
        whole = set(given) >= set(_QUANTITIES)
        own = dict(given) if whole else {**class_values(name, field_t), **given}
        known_adc &= own["adc"] is not None
        row = [own[q] or 0.0 for q in _QUANTITIES]
        table[:, known.index(name)] = torch.tensor(row)
    if unused := sorted(set(values or {}) - here):
        raise ValueError(
            f"patient_from_labels: values for {unused}, which the volume does not hold"
        )
    fat = [known.index(n) for n in ("fat", "marrow")]
    t1, t2, pd, adc = table.to(index.device)[:, index.long()]
    ppm = torch.where((index == fat[0]) | (index == fat[1]), -3.4, 0.0)
    marks = {label for of in LESION_LABELS.values() for label in of}
    lesion = _mask(index, known, sorted(marks)).float()

    count, ny, nx = index.shape
    fov = (ny * spacing[1], nx * spacing[2])
    extent = [int(inside.any(a).any(b).sum()) for a, b in ((2, 1), (2, 0), (1, 0))]
    semi = [0.5 * extent[i] * spacing[i] for i in (2, 1, 0)]
    record = {
        "simulated": "SIMULATED", "source": "the caller's label volume", "anatomy": anatomy,
        "pathology": "labels", "labels": sorted(here), "values": "tissue table at every voxel of a label",
    }  # fmt: skip
    if anatomy == "brain":
        record["pial_semi_axes_mm"] = semi
    out = []
    for i in range(count):
        z = (i - middle) * spacing[0]
        own = {"slice_z_mm": z, "volume": {"index": i, "slices": count, "z_mm": z}}
        out.append(TissueMaps(
            t1_ms=t1[i], t2_ms=t2[i], pd=pd[i], adc=adc[i], ppm=ppm[i], labels=index[i],
            lesion=lesion[i], adc_known=known_adc, field_t=float(field_t), fov_mm=fov,
            slice_mm=spacing[0], label_names=known, record={**record, **own}, oversample=1,
        ))  # fmt: skip
    return tuple(out)


def _mask(index: Any, known: Sequence[str], names: Sequence[str]) -> Any:
    import torch

    wanted = torch.tensor([n in names for n in known], device=index.device)
    return wanted[index.long()]


def maps_b0(
    stack: Sequence[TissueMaps],
    *,
    b0: tuple[float, float, float] | None = None,
    shim: int = 2,
) -> Any:
    """The off-resonance in Hz ``(slice, h, w)`` that the air in and around ``stack``, equally spaced slices
    inferior first, makes: the counterpart of ``patient_susceptibility.volume_b0`` for maps that no
    ``PatientSpec`` describes. ``b0`` is the direction of the static field, else that of the anatomy; ``shim`` as
    there, one for the volume. The first and the last slice go on beyond the volume, so let it reach
    into the air above the head.

    It costs one FFT over about 8 times the voxels of the volume. Give the result to
    ``patient_field.carry_b0``."""
    import torch

    stack = list(stack)
    if len(stack) < 2 or any(m.pd.ndim != 2 or m.pd.shape != stack[0].pd.shape for m in stack):
        raise ValueError("maps_b0: needs two or more slices of one shape")
    if shim not in (0, 1, 2):
        raise ValueError(f"shim must be 0, 1 or 2, got {shim!r}")
    first = stack[0]
    if b0 is None:
        if first.record.get("anatomy") not in B0:
            raise ValueError("maps_b0: give b0, the direction (x, y, z) of the static field")
        b0 = B0[first.record["anatomy"]]
    chi = susceptibility_of(stack)
    count, h, w = chi.shape
    py, px, pz = h // 2, w // 2, max(1, count // 2)
    chi = torch.cat([chi[:1].expand(pz, -1, -1), chi, chi[-1:].expand(pz, -1, -1)])
    chi = torch.nn.functional.pad(chi, (px, px, py, py))
    step = (float(first.slice_mm), first.fov_mm[0] / h, first.fov_mm[1] / w)
    shift = susceptibility_field(chi, step, b0)[pz : pz + count, py : py + h, px : px + w]
    shift = shift * GAMMA * 1e-6 * float(first.field_t)
    matrix = (h // first.oversample, w // first.oversample)
    where = positions((h, w), matrix, first.fov_mm, device=chi.device)
    size = float(max(first.fov_mm))
    z = [(i - count // 2) * step[0] for i in range(count)]
    basis = torch.stack([_terms(where, shim, size, v) for v in z], 1)
    solid = torch.stack([_signals(m) for m in stack])
    held = basis[:, solid].double()
    normal = torch.linalg.pinv(held @ held.T, rtol=1e-10, hermitian=True)
    fit = (normal @ (held @ shift[solid].double())).float()
    with exact_products(shift):
        return shift - torch.einsum("t,tzyx->zyx", fit, basis)
