"""A mouse or a rat, brain or trunk, at 7 to 11.7 T, with a T1 and T2 measurement. SIMULATED.

:func:`render_rodent` draws a transverse slice of ellipsoids as ``TissueMaps``, which every scan of the twin takes. :func:`measure_relaxation` plays spin echoes of several TR and TE and
:func:`fit_relaxation` gives T1 and T2 back.

The mouse brain has the volumes of its isocortex, hippocampus and deep nuclei (doi:10.1002/mrm.30529). ASSUMPTIONS: every shape and place, all sizes of the trunk, a rat as a mouse
:data:`SCALE` times as long, the gain of a small coil, gradients of 400 mT/m. Not modelled: heartbeat and breathing, field
inhomogeneity and T2* of the tissue (put ``b0_hz`` on the scanner), disease, fur, the holder. Strains differ by a seeded size only.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from spectramr_io import _native
from spectramr_io.rodent_tissue import TISSUES, rodent_tissue
from spectramr_io.tissue_maps import TissueMaps

__all__ = [
    "GAIN", "LIMITS", "SCALE", "RodentSpec", "fit_relaxation", "measure_relaxation", "render_rodent", "rodent_scanner", "volume_mm3",
]  # fmt: skip

#: Length over that of a mouse, and SNR of its coil over that of a coil for a human head.
SCALE = {"mouse": 1.0, "rat": 1.6}
GAIN = {"mouse": 20.0, "rat": 10.0}
#: Options of ``sequence_library`` for the gradients of a small bore.
LIMITS = {"max_grad_mt_m": 400.0, "max_slew_t_m_s": 3000.0}

#: ``(tissue, centre, semi-axes)`` in mm of a mouse, x to its left, y down (to its belly), z to its tail; later ones lie on top.
_Shape = tuple[str, tuple[float, float, float], tuple[float, float, float]]
_BRAIN: tuple[_Shape, ...] = (
    ("muscle", (0.0, 1.0, 0.0), (8.2, 7.2, 12.0)),
    ("bone", (0.0, 0.0, 0.0), (5.9, 4.5, 8.1)),
    ("csf", (0.0, 0.0, 0.0), (5.4, 4.0, 7.6)),
    ("cerebellum_brainstem", (0.0, 0.0, 0.0), (5.2, 3.8, 7.4)),
)
#: The cortex is the upper half of the brain outside this share of its semi-axes.
_INNER = 0.8775
_LINING = 0.05
_DEEP: tuple[_Shape, ...] = (
    ("deep_grey", (-1.6, 0.5, -0.8), (1.3, 1.45, 2.362)),
    ("deep_grey", (1.6, 0.5, -0.8), (1.3, 1.45, 2.362)),
    ("hippocampus", (-1.75, -1.55, 1.2), (1.6, 0.95, 2.293)),
    ("hippocampus", (1.75, -1.55, 1.2), (1.6, 0.95, 2.293)),
    ("csf", (0.0, 0.3, 0.0), (0.2, 1.4, 1.5)),
)
_TRUNK: tuple[_Shape, ...] = (
    ("fat", (0.0, 0.0, 0.0), (13.0, 11.0, 40.0)),
    ("muscle", (0.0, 0.0, 0.0), (11.8, 9.8, 38.0)),
    ("bone", (0.0, -7.0, 0.0), (1.6, 1.4, 36.0)),
    ("csf", (0.0, -7.0, 0.0), (0.7, 0.6, 36.0)),
    ("lung", (-5.2, 0.0, -10.0), (4.2, 5.5, 8.0)),
    ("lung", (5.2, 0.0, -10.0), (4.2, 5.5, 8.0)),
    ("myocardium", (1.0, 2.5, -10.0), (3.4, 3.2, 4.2)),
    ("blood", (1.0, 2.5, -10.0), (2.1, 1.9, 3.0)),
    ("liver", (-1.5, 1.5, 4.0), (8.5, 6.0, 5.5)),
    ("kidney", (-6.0, -4.0, 14.0), (2.6, 2.2, 5.0)),
    ("kidney", (6.0, -4.0, 16.0), (2.6, 2.2, 5.0)),
)
_REGIONS = ("brain", "trunk")


@dataclass(frozen=True)
class RodentSpec:
    """One animal. ``size_cv`` is the spread of its length from ``seed``; 0 is the animal of the table."""

    species: str = "mouse"
    region: str = "brain"
    seed: int = 0
    size_cv: float = 0.0

    def __post_init__(self) -> None:
        if self.species not in SCALE:
            raise ValueError(f"rodent: species is one of {list(SCALE)}, got {self.species!r}")
        if self.region not in _REGIONS:
            raise ValueError(f"rodent: region is one of {list(_REGIONS)}, got {self.region!r}")
        if not 0 <= self.size_cv <= 0.2:
            raise ValueError(f"rodent: size_cv is in [0, 0.2], got {self.size_cv}")

    def length(self) -> float:
        """The size of this animal over that of the table of the mouse."""
        import torch

        g = torch.Generator().manual_seed(_native.derive_seed(int(self.seed), "rodent_size", []))
        return SCALE[self.species] * (1 + self.size_cv * float(torch.randn(1, generator=g).clamp(-2, 2)))  # fmt: skip


def _inside(where: Any, shape: _Shape, share: float = 1.0) -> Any:
    _, centre, axes = shape
    return sum(((w - c) / (a * share)) ** 2 for w, c, a in zip(where, centre, axes, strict=True)) <= 1  # fmt: skip


def _labels(where: Any, region: str) -> Any:
    """uint8 index into ``TISSUES`` at ``where`` (x, y, z) in mm of the mouse of the table."""
    import torch

    names = list(TISSUES)
    out = torch.zeros_like(where[0] + where[1] + where[2], dtype=torch.uint8)

    def paint(mask: Any, tissue: str) -> None:
        out[mask] = names.index(tissue)

    for shape in _BRAIN if region == "brain" else _TRUNK:
        paint(_inside(where, shape), shape[0])
    if region == "brain":
        brain, upper = _BRAIN[-1], where[1] <= 0
        inner = _inside(where, brain, _INNER)
        paint(_inside(where, brain) & ~inner & upper, "cortical_grey")
        paint(inner & ~_inside(where, brain, _INNER - _LINING) & upper, "white_matter")
        for shape in _DEEP:
            paint(_inside(where, shape), shape[0])
    return out


def render_rodent(
    spec: RodentSpec, *, matrix: int, fov_mm: float, field_t: float, slice_mm: float = 0.8, z_mm: float = 0.0, oversample: int = 2,
    device: Any = "cpu",
) -> TissueMaps:  # fmt: skip
    """The slice at ``z_mm`` (to the tail) of ``spec`` as maps of ``matrix * oversample`` cells a side. The slice has the tissue of its middle all through."""
    import torch

    if matrix < 1 or oversample < 1 or not min(fov_mm, slice_mm) > 0:
        raise ValueError("rodent: matrix, oversample, fov_mm and slice_mm must be positive")
    n, k = matrix * oversample, spec.length()
    at = ((torch.arange(n, device=device, dtype=torch.float64) + 0.5) / n - 0.5) * fov_mm / k
    y, x = torch.meshgrid(at, at, indexing="ij")
    labels = _labels((x, y, torch.full_like(x, z_mm / k)), spec.region)
    if not bool(labels.any()):
        raise ValueError(f"rodent: the slice at {z_mm} mm lies outside the animal")
    known = {name: rodent_tissue(name, spec.species, field_t) for name in TISSUES}
    index = labels.long()
    of = lambda key: torch.tensor([getattr(m, key) for m, _ in known.values()], device=device)[index]  # fmt: skip  # noqa: E731
    present = {list(TISSUES)[i] for i in labels.unique().tolist()}
    record = {
        "simulated": "SIMULATED", "rodent": asdict(spec), "length": k, "z_mm": z_mm,
        "tissues": {name: {**asdict(m), "status": status} for name, (m, status) in known.items() if name in present},
    }  # fmt: skip
    return TissueMaps(
        of("t1_ms"), of("t2_ms"), of("pd"), of("adc"), of("ppm"), labels, torch.zeros_like(of("pd")), True, float(field_t),
        (float(fov_mm), float(fov_mm)), float(slice_mm), tuple(TISSUES), record, oversample,
    )  # fmt: skip


def volume_mm3(
    spec: RodentSpec, tissue: str, *, step_mm: float = 0.1, device: Any = "cpu"
) -> float:
    """The volume of ``tissue`` in the whole animal, counted on a grid of ``step_mm``."""
    import torch

    if tissue not in TISSUES:
        raise ValueError(f"rodent: unknown tissue {tissue!r}; known: {list(TISSUES)}")
    reach = (_BRAIN if spec.region == "brain" else _TRUNK)[0]
    axes = [
        torch.arange(c - a, c + a, step_mm, device=device) + step_mm / 2
        for c, a in zip(reach[1], reach[2], strict=True)
    ]
    grid = torch.meshgrid(*axes, indexing="ij")
    count = (_labels(grid, spec.region) == list(TISSUES).index(tissue)).sum()
    return int(count) * (step_mm * spec.length()) ** 3


def rodent_scanner(field_t: float, species: str = "mouse", **options: Any) -> Any:
    """A ``ScannerCondition`` with the signal of a coil that fits the animal; ``options`` are its other fields."""
    from spectramr_io.scanner_twin import ScannerCondition

    if species not in GAIN:
        raise ValueError(f"rodent: species is one of {list(GAIN)}, got {species!r}")
    given: dict[str, Any] = {"n_coils": 4, "coil_seed": 0, "snr0": 12.0 * GAIN[species], **options}
    return ScannerCondition(field_t, **given)


def measure_relaxation(
    maps: TissueMaps, scanner: Any, *, matrix: int, noise_seed: int | None, te_ms: tuple[float, ...] = (10.0, 20.0, 35.0, 55.0),
    tr_ms: tuple[float, ...] = (400.0, 900.0, 2000.0), long_tr_ms: float = 6000.0, dwell_us: float = 10.0,
) -> tuple[Any, tuple[tuple[float, float], ...]]:  # fmt: skip
    """``(images, times)``: signed ``(scan, ny, nx)``, in phase with the first, of spin echoes at ``times`` (TR, TE) in ms, every ``te_ms`` at the long TR and every ``tr_ms`` at the first TE."""
    import torch

    from spectramr_io.scanner_twin import object_coils, play
    from spectramr_io.sequence_library import parsed_sequence

    times = (*((long_tr_ms, te) for te in te_ms), *((tr, te_ms[0]) for tr in tr_ms))
    coils = object_coils(scanner, maps, (matrix, matrix))
    pool = lambda t: torch.nn.functional.avg_pool2d(t, maps.oversample)  # noqa: E731
    maps_c = torch.complex(pool(coils.real), pool(coils.imag))
    images = []
    for i, (tr, te) in enumerate(times):
        seq = parsed_sequence(
            "spin_echo", ideal_spoiling=True, matrix=(matrix, matrix), fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, tr_ms=tr, te_ms=te, dwell_us=dwell_us,
            dummies=1, **LIMITS,
        )  # fmt: skip
        seed = None if noise_seed is None else _native.derive_seed(int(noise_seed), "rodent_scan", [i])  # fmt: skip
        signal = play(seq, maps, scanner, matrix=(matrix, matrix), noise_seed=seed).signal
        k = torch.fft.ifftshift(signal.unflatten(-1, (matrix, -1)), dim=(-2, -1))
        image = torch.fft.fftshift(torch.fft.ifft2(k), dim=(-2, -1))
        images.append((image * maps_c.conj()).sum(0) / maps_c.abs().square().sum(0))
    # The phase of the strongest image keeps the rest signed, so noise has no floor.
    turn = torch.exp(-1j * images[0].angle())
    return torch.stack([(image * turn).real for image in images]), times


def fit_relaxation(images: Any, times: tuple[tuple[float, float], ...]) -> tuple[Any, Any]:
    """``(t1_ms, t2_ms)`` of every voxel of :func:`measure_relaxation`: the best of 600 decays over TE (T2 of 2 to 300 ms), then of 600 recoveries over TR (T1 of 200 to 6000 ms)."""
    import torch

    from spectramr_io.dispatch import exact_products

    tr, te = torch.tensor(times, device=images.device, dtype=torch.float64).T
    s = images.double().flatten(1)
    longest, first = tr == tr.max(), te == te[0]
    if int(longest.sum()) < 2 or int(first.sum()) < 3:
        raise ValueError("rodent: needs two TE at the longest TR and three TR at the first TE")

    def best(curve: Any, seen: Any, grid: Any) -> Any:
        curve = curve / curve.norm(dim=0)
        with exact_products(curve):
            at = (curve.T @ seen).argmax(0)
        return grid[at].reshape(images.shape[1:]).float()

    grid = lambda low, high: torch.logspace(  # noqa: E731
        math.log10(low), math.log10(high), 600, device=s.device, dtype=torch.float64
    )
    t1, t2 = grid(200, 6000), grid(2, 300)
    r, half = tr[first][:, None], te[0] / 2
    recovery = 1 - 2 * torch.exp(-(r - half) / t1) + torch.exp(-r / t1)
    decay = torch.exp(-te[longest][:, None] / t2)
    return best(recovery, s[first], t1), best(decay, s[longest], t2)
