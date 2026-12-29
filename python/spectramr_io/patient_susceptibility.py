"""Off-resonance from the gas in and around a virtual patient: lungs, airway, bowel, rectum, the sinuses and
ears of a head that has them (``details=("sinuses",)``), and the air outside.

The field of a susceptibility ``chi`` in a static field along ``b`` is the convolution with the
dipole kernel ``1/3 - (k.b)^2 / k^2`` (Lorentz sphere included), which needs the third dimension:
the patient is rendered as a coarse stack. Along z that stack repeats, in plane it is surrounded
by air. SIMULATED. Susceptibilities relative to air are assumptions of the order of the 9.4 ppm
between water and air; a lung is taken as one quarter tissue.

A field that varies across a voxel also takes signal from it (T2*): ``intravoxel_spread`` gives
the change across one cell of the object grid in plane, the variation between cells being summed
by the scan itself, and across the whole slice, which a two-dimensional scan does not resolve. Set
it as ``ScannerCondition.b0_spread_hz``. The field is computed on cells of 5 mm and interpolated,
so the gradient at a gas boundary is smoothed over that length and the loss there is a lower bound.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.nuclei import GAMMA_CODATA_HZ_T
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_fields import positions

__all__ = [
    "CHI_PPM",
    "field_direction",
    "intravoxel_spread",
    "patient_b0",
    "patient_b0_spread",
    "shim_fit",
    "susceptibility_field",
    "susceptibility_of",
    "volume_b0",
]

#: Volume susceptibility relative to air, ppm; every other tissue counts as water.
CHI_PPM = {"background": 0.0, "gas": 0.0, "lung": -2.4}
WATER_PPM = -9.4
#: The static field of a horizontal bore in the axes (x, y, z) of each anatomy's slice: a short axis is oblique to it.
B0 = {
    "brain": (0.0, 0.0, 1.0),
    "knee": (0.0, 1.0, 0.0),
    "heart": (0.0, 0.5, -0.87),
    "abdomen": (0.0, 0.0, 1.0),
    "prostate": (0.0, 0.0, 1.0),
    "breast": (0.0, 0.0, 1.0),
    "lumbar_spine": (0.0, 1.0, 0.0),
    "neck": (0.0, 0.0, 1.0),
    "shoulder": (0.0, 1.0, 0.0),
    "fetus": (0.0, 0.0, 1.0),
    "female_pelvis": (0.0, 0.0, 1.0),
    "thorax": (0.0, 0.0, 1.0),
    "hip": (0.0, 1.0, 0.0),
}
#: How far the stack reaches on either side of the slice, mm.
REACH_MM = {
    "brain": 60.0, "knee": 30.0, "heart": 160.0, "abdomen": 160.0, "prostate": 160.0, "breast": 160.0,
    "lumbar_spine": 160.0, "neck": 60.0, "shoulder": 60.0, "fetus": 160.0, "female_pelvis": 120.0, "thorax": 160.0,
    "hip": 60.0,
}  # fmt: skip
#: That of a patient with a detail of the scene that goes further.
DETAIL_REACH_MM = {("brain", "sinuses"): 100.0, ("brain", "true_shape"): 100.0}
#: Hz per tesla.
GAMMA = GAMMA_CODATA_HZ_T


def field_direction(anatomy: str, b0: Any = None) -> tuple[float, ...]:
    """The direction ``(x, y, z)`` of the static field in the axes of the slice of ``anatomy``: along the patient (:data:`B0`) for None,
    along ``"x"``, ``"y"`` or ``"z"`` as in ``ScannerCondition.b0_axis``, or ``b0`` itself."""
    if b0 is None:
        return B0[anatomy]
    if isinstance(b0, str):
        if b0 not in ("x", "y", "z"):
            raise ValueError(f"b0 must be 'x', 'y', 'z' or a direction (x, y, z), got {b0!r}")
        return tuple(float(b0 == axis) for axis in "xyz")
    return tuple(float(v) for v in b0)


def susceptibility_field(chi_ppm: Any, step_mm: tuple[float, float, float], b0: Any) -> Any:
    """The relative field shift, ppm, of the float32 ``(z, y, x)`` ``chi_ppm``, periodic on the grid
    and with zero mean; ``b0`` is the direction ``(x, y, z)`` of the static field. Runs on the tensor's
    device."""
    import torch

    length = sum(float(v) ** 2 for v in b0) ** 0.5
    if len(b0) != 3 or not length > 0:
        raise ValueError(f"b0 must be a direction (x, y, z), got {b0!r}")
    if chi_ppm.ndim != 3:
        raise ValueError(f"chi_ppm must be (z, y, x), got {tuple(chi_ppm.shape)}")
    freq = [
        torch.fft.fftfreq(n, d, dtype=torch.float32, device=chi_ppm.device)
        for n, d in zip(chi_ppm.shape, step_mm, strict=True)
    ]
    k = torch.meshgrid(*freq, indexing="ij")
    square = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    along = sum(kk * float(v) / length for kk, v in zip(k, tuple(b0)[::-1], strict=True)) ** 2
    kernel = 1.0 / 3.0 - along / torch.where(square > 0, square, 1.0)
    kernel[0, 0, 0] = 0.0
    return torch.fft.ifftn(torch.fft.fftn(chi_ppm) * kernel).real


def susceptibility_of(stack: Sequence[Any]) -> Any:
    """Susceptibility over air, ppm, ``(slice, h, w)`` float32, of the labels of ``stack``."""
    import torch

    names = stack[0].label_names
    values = [CHI_PPM.get(name, WATER_PPM) for name in names]
    table = torch.tensor(values, dtype=torch.float32, device=stack[0].pd.device)
    return table[torch.stack([m.labels for m in stack]).long()]


def patient_b0(
    spec: PatientSpec,
    *,
    matrix: int,
    fov_mm: float,
    field_t: float,
    device: Any = "cpu",
    oversample: int = 2,
    phase: tuple[float, float] = (0.0, 0.0),
    shim: int = 2,
    cell_mm: float = 5.0,
    offset_mm: float = 0.0,
    shim_phase: tuple[float, float] | None = None,
    parts: bool = False,
    b0: Any = None,
) -> Any:
    """The off-resonance in Hz of the slice ``offset_mm`` from the reference one of ``spec``, float32
    on the object grid of ``render_patient`` with the same arguments: the ``b0_hz`` of a
    ``ScannerCondition``.

    ``shim`` is the order of the polynomial in x and y taken out over the tissue of the reference
    slice that gives signal: 0 the mean, 1 the slopes, 2 the curvatures too. It is fitted to the patient
    in ``shim_phase``, None for ``phase`` itself: a scanner is shimmed once, so the phases of a breath
    need one ``shim_phase``. ``b0`` turns the static field, as that of an open magnet across the patient: see :func:`field_direction`.

    ``parts=True`` returns ``(tissue, shim)`` instead, whose sum is that field: the tissue takes its
    part along when it moves (``patient_field.carry_b0``), the shim stays with the scanner.
    """
    at = _patient_field(
        spec, matrix, fov_mm, field_t, device, oversample, phase, shim, cell_mm, b0, shim_phase
    )
    tissue, made = at(offset_mm)
    return (tissue, made) if parts else tissue + made


def patient_b0_spread(
    spec: PatientSpec,
    *,
    slice_mm: float,
    matrix: int,
    fov_mm: float,
    field_t: float,
    device: Any = "cpu",
    oversample: int = 2,
    phase: tuple[float, float] = (0.0, 0.0),
    shim: int = 2,
    cell_mm: float = 5.0,
    offset_mm: float = 0.0,
    b0: Any = None,
) -> tuple[Any, Any]:
    """``(b0, through)``: :func:`patient_b0`, and how far the field changes across a slice of
    ``slice_mm``, ``|f(z + slice/2) - f(z - slice/2)|`` in Hz."""
    if not slice_mm > 0:
        raise ValueError(f"slice_mm must be positive, got {slice_mm}")
    at = _patient_field(spec, matrix, fov_mm, field_t, device, oversample, phase, shim, cell_mm, b0)
    whole = lambda z: sum(at(z))  # noqa: E731
    return whole(offset_mm), (
        whole(offset_mm + slice_mm / 2) - whole(offset_mm - slice_mm / 2)
    ).abs()


def intravoxel_spread(b0_hz: Any, through_hz: Any = 0.0) -> Any:
    """``(3, ...)`` float32: the spread of the off-resonance ``b0_hz`` ``(..., h, w)`` across one of
    its cells along x, y (central differences) and across the slice along z (``through_hz``, a number
    or the shape of ``b0_hz``), Hz. The ``b0_spread_hz`` of a ``ScannerCondition``."""
    import torch

    if b0_hz.ndim < 2 or min(b0_hz.shape[-2:]) < 2:
        raise ValueError(f"b0_hz must be (..., h, w), got {tuple(b0_hz.shape)}")
    b0 = b0_hz.float()
    y, x = torch.gradient(b0, dim=(-2, -1))
    z = torch.as_tensor(through_hz, dtype=torch.float32, device=b0.device).expand(b0.shape)
    return torch.stack([x.abs(), y.abs(), z.abs()])


def _patient_field(
    spec: PatientSpec,
    matrix: int,
    fov_mm: float,
    field_t: float,
    device: Any,
    oversample: int,
    phase: tuple[float, float],
    shim: int,
    cell_mm: float,
    b0: Any = None,
    shim_phase: tuple[float, float] | None = None,
) -> Any:
    """``at(offset_mm)``, the field of the tissue in any slice of the stack, linear between its slices,
    and that of the shim."""
    import torch

    shift, stack, n, count = _coarse_shift(
        spec, matrix, fov_mm, field_t, device, phase, shim, cell_mm, b0
    )
    step = fov_mm / n
    where = positions((matrix * oversample,) * 2, (matrix, matrix), (fov_mm, fov_mm),
                      offset_mm=0.0, device=shift.device)  # fmt: skip
    coarse = positions((n, n), (n, n), (fov_mm, fov_mm), offset_mm=0.0, device=shift.device)
    given, whole = _shimmed(
        shift, stack, spec, matrix, fov_mm, field_t, device, phase, shim, cell_mm, b0, shim_phase
    )
    solid = _signals(whole[count // 2])
    basis = _terms(coarse, shim, fov_mm)[:, solid].T.double()
    fit = torch.linalg.lstsq(basis, given[count // 2][solid].double()[:, None]).solution[:, 0]
    with exact_products(shift):
        trend = torch.einsum("t,tyx->yx", fit.float(), _terms(where, shim, fov_mm))

    def at(offset_mm: float) -> Any:
        plane = count // 2 + float(offset_mm) / step
        if not 0 <= plane <= count - 1:
            raise ValueError(f"offset {offset_mm} mm lies outside the {count} slices of the field")
        low = min(int(plane), count - 2)
        share = plane - low
        slab = shift[low] if share == 0 else torch.lerp(shift[low], shift[low + 1], share)
        return _on_object_grid(slab, matrix, fov_mm, oversample), -trend

    return at


def volume_b0(
    spec: PatientSpec,
    *,
    matrix: int,
    fov_mm: float,
    slices: int,
    slice_mm: float,
    field_t: float,
    device: Any = "cpu",
    oversample: int = 2,
    phase: tuple[float, float] = (0.0, 0.0),
    shim: int = 2,
    cell_mm: float = 5.0,
    shim_phase: tuple[float, float] | None = None,
    parts: bool = False,
    b0: Any = None,
) -> Any:
    """``patient_b0`` of every slice of ``render_volume`` with the same arguments, ``(slices, h, w)``
    Hz: linear between the coarse layers, and with one shim for the slab, whose terms of order
    ``shim`` include z, xz, yz and z^2. ``shim_phase``, ``parts`` and ``b0`` as there."""
    import torch

    shift, stack, n, count = _coarse_shift(
        spec, matrix, fov_mm, field_t, device, phase, shim, cell_mm, b0
    )
    step = fov_mm / n
    at = (torch.arange(slices, device=shift.device) - slices // 2) * (float(slice_mm) / step)
    at = at + count // 2
    if slices < 1 or not (float(at[0]) >= 0 and float(at[-1]) <= count - 1):
        raise ValueError(
            f"volume_b0: {slices} slices of {slice_mm:g} mm leave the {count * step:g} mm of the "
            f"{spec.anatomy} that are rendered"
        )
    low = at.floor().long().clamp(max=count - 2)
    share = (at - low)[:, None, None]
    between = lambda s: s[low] * (1.0 - share) + s[low + 1] * share  # noqa: E731
    given, whole = _shimmed(
        shift, stack, spec, matrix, fov_mm, field_t, device, phase, shim, cell_mm, b0, shim_phase
    )
    solid = torch.stack([_signals(whole[i]) for i in at.round().long().tolist()])
    coarse = positions((n, n), (n, n), (fov_mm, fov_mm), device=shift.device)
    where = positions((matrix * oversample,) * 2, (matrix, matrix), (fov_mm, fov_mm),
                      device=shift.device)  # fmt: skip
    z = [(i - slices // 2) * float(slice_mm) for i in range(slices)]
    basis = torch.stack([_terms(coarse, shim, fov_mm, v) for v in z], 1)
    fit = shim_fit(basis[:, solid], between(given)[solid])
    tissue = torch.stack(
        [_on_object_grid(layer, matrix, fov_mm, oversample) for layer in between(shift)]
    )
    with exact_products(shift):
        made = [-torch.einsum("t,tyx->yx", fit, _terms(where, shim, fov_mm, v)) for v in z]
    made = torch.stack(made)
    return (tissue, made) if parts else tissue + made


def shim_fit(basis: Any, field_hz: Any) -> Any:
    """The weights ``(term,)`` float32 of ``basis`` ``(term, n)`` nearest to ``field_hz`` ``(n,)``."""
    import torch

    basis = basis.double()
    # A slab of one or two slices leaves the terms in z dependent.
    normal = torch.linalg.pinv(basis @ basis.T, rtol=1e-10, hermitian=True)
    return (normal @ (basis @ field_hz.double())).float()


def _shimmed(
    shift: Any, stack: Any, spec: PatientSpec, matrix: int, fov_mm: float, field_t: float, device: Any,
    phase: Any, shim: int, cell_mm: float, b0: Any, shim_phase: Any,
) -> tuple[Any, Any]:  # fmt: skip
    """``(shift, stack)`` of the patient as it lay when the scanner was shimmed."""
    if shim_phase is None or tuple(shim_phase) == tuple(phase):
        return shift, stack
    return _coarse_shift(spec, matrix, fov_mm, field_t, device, shim_phase, shim, cell_mm, b0)[:2]


def _coarse_shift(
    spec: PatientSpec, matrix: int, fov_mm: float, field_t: float, device: Any, phase: Any,
    shim: int, cell_mm: float, b0: Any,
) -> tuple[Any, Any, int, int]:  # fmt: skip
    """``(shift (count, n, n) in Hz, the coarse stack of maps, n, count)``."""
    import torch

    if shim not in (0, 1, 2):
        raise ValueError(f"shim must be 0, 1 or 2, got {shim!r}")
    n = 2 * max(8, round(fov_mm / cell_mm / 2))
    step = fov_mm / n
    further = [mm for (a, d), mm in DETAIL_REACH_MM.items() if a == spec.anatomy and d in spec.details]
    count = 2 * int(max([REACH_MM[spec.anatomy], *further]) / step)
    stack = render_volume(
        spec, matrix=n, fov_mm=fov_mm, slices=count, slice_mm=step, field_t=field_t,
        device=device, oversample=1, phase=phase,
    )  # fmt: skip
    chi = susceptibility_of(stack)
    pad = n // 2
    chi = torch.nn.functional.pad(chi, (pad, pad, pad, pad))
    shift = susceptibility_field(chi, (step, step, step), field_direction(spec.anatomy, b0))
    return shift[:, pad:-pad, pad:-pad] * GAMMA * 1e-6 * float(field_t), stack, n, count


def _signals(maps: Any) -> Any:
    """Where the shim is fitted."""
    return (maps.pd > 0) & (maps.labels != maps.label_names.index("lung"))


def _terms(where: Any, order: int, fov_mm: float, z_mm: float | None = None) -> Any:
    """The polynomials of the shim; those with z only for a volume, whose slice is at ``z_mm``."""
    import torch

    x, y = (2.0 * where[i].float() / fov_mm for i in (0, 1))
    terms = [torch.ones_like(x), x, y, x * y, x * x, y * y][: (1, 3, 6)[order]]
    if z_mm is not None:
        z = torch.full_like(x, 2.0 * z_mm / fov_mm)
        terms += [z, x * z, y * z, z * z][: (0, 1, 4)[order]]
    return torch.stack(terms)


def _on_object_grid(coarse: Any, matrix: int, fov_mm: float, oversample: int) -> Any:
    """Bilinear, from pixel centres at ``(i - n / 2) d`` to the cells of the object grid."""
    import torch

    n, m = coarse.shape[-1], matrix * oversample
    at = positions((m, m), (matrix, matrix), (fov_mm, fov_mm), offset_mm=0.0, device=coarse.device)
    grid = (at[:2] / (fov_mm / n) + n // 2) * 2.0 / (n - 1) - 1.0
    points = torch.stack([grid[0], grid[1]], dim=-1)[None].float()
    return torch.nn.functional.grid_sample(
        coarse[None, None].float(), points, mode="bilinear", padding_mode="border",
        align_corners=True,
    )[0, 0]  # fmt: skip
