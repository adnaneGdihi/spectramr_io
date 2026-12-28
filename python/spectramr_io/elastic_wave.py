r"""MR elastography forward: a shear wave through a patient, and the phase that motion-encoding gradients make of it. SIMULATED.

:func:`shear_wave` solves the steady state of a wave that shakes along the slice axis and travels in the slice,

.. math:: -\rho\,\omega^2 u = \nabla\cdot(G\,\nabla u), \qquad G = G' + i G'',

on the cells of the maps, with the measured modulus of each tissue (``tissue_stiffness``). The rim of the object under ``driver`` moves with a given
amplitude, the rest of it is free. The equations are solved directly, a row at a time, so there is no iteration to
converge. :func:`acquire_elastography` scans the phase :math:`\varphi = \gamma\int \mathbf g\cdot\mathbf u\,dt` with both signs of the gradient at several
offsets of the wave; :func:`stiffness_map` takes it back to a modulus with ``elastography``.

Not modelled: motion in the slice and compression waves, waves that cross the slice, sliding between tissues, tension of fibres, the
loss of signal from motion within a cell. The density is the same in all tissue. A cell of the maps must be small against the wavelength.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from spectramr_io.image_grid import centred_image
from spectramr_io.many_fields import play_factors
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.sequence_encoding import cartesian
from spectramr_io.slice_layout import one_slice
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import present, refuse_unknown
from spectramr_io.tissue_stiffness import modulus

__all__ = [
    "DRIVERS", "Elastography", "MotionEncoding", "Wave", "acquire_elastography", "phase_seen", "shear_wave", "stiffness_map",
]  # fmt: skip

#: Where the object is shaken: a test of its rim by the angle from the centre, ``x`` to the right and ``y`` down.
DRIVERS: dict[str, Callable[[Any, Any], Any]] = {
    "all": lambda x, y: x == x,
    "back": lambda x, y: y > 0.8,
    "front": lambda x, y: y < -0.8,
    "right": lambda x, y: x > 0.8,
}


@dataclass(frozen=True)
class MotionEncoding:
    """``cycles`` periods of a sinusoidal gradient of ``gradient_hz`` (None: that of the wave) and ``amplitude_mt_m`` along the slice axis,
    before the readout."""

    amplitude_mt_m: float = 30.0
    cycles: int = 1
    gradient_hz: float | None = None

    def __post_init__(self) -> None:
        if not (self.amplitude_mt_m > 0 and self.cycles >= 1 and int(self.cycles) == self.cycles):
            raise ValueError("elastic_wave: needs amplitude_mt_m > 0 and a whole number of cycles")
        if self.gradient_hz is not None and not self.gradient_hz > 0:
            raise ValueError("elastic_wave: gradient_hz must be positive")

    def duration_ms(self, frequency: float) -> float:
        return 1e3 * self.cycles / (self.gradient_hz or frequency)

    def radians_per_um(self, frequency: float) -> complex:
        r"""``E`` with ``phase = Re(E u)``: :math:`2\pi\bar\gamma\int g(t) e^{i\omega t} dt` in closed form."""
        g, w = 2 * math.pi * (self.gradient_hz or frequency), 2 * math.pi * frequency
        end = 2 * math.pi * self.cycles / g
        scale = 2 * math.pi * GAMMA_HZ_PER_T * self.amplitude_mt_m * 1e-3 * 1e-6
        if math.isclose(g, w, rel_tol=1e-9):
            return scale * 0.5j * end
        turned = complex(math.cos(w * end), math.sin(w * end))
        return scale * g * (1 - turned) / (g * g - w * w)


@dataclass(frozen=True)
class Wave:
    """``displacement_um`` complex64 ``(h, w)`` on the cells of the maps: ``Re(u exp(i omega t))`` along the slice axis. ``storage`` and
    ``loss`` in Pa are the truth, 0 outside the object."""

    displacement_um: Any
    storage: Any
    loss: Any
    frequency: float
    density: float
    record: dict


def _solve(g: Any, held: Any, value: Any, step_m: tuple[float, float], scale: float) -> Any:
    """``div(g grad u) + scale u = 0`` with ``u = value`` in the cells ``held``; faces to cells with ``g = 0`` carry nothing. The rows are
    eliminated one after the other."""
    import torch

    h, w = g.shape
    face = lambda a, b: 2 * a * b / torch.where((a + b) == 0, 1.0, a + b)  # noqa: E731
    down = torch.zeros_like(g)
    down[:-1] = face(g[:-1], g[1:]) / step_m[0] ** 2
    right = torch.zeros_like(g)
    right[:, :-1] = face(g[:, :-1], g[:, 1:]) / step_m[1] ** 2
    up, left = down.roll(1, 0), right.roll(1, 1)
    free = (g != 0) & ~held
    size = g.abs().max() / step_m[0] ** 2
    middle = torch.where(free, scale - up - down - left - right, size + 0j)
    up, down, left, right = (torch.where(free, x, 0.0) for x in (up, down, left, right))
    known = torch.where(held, value * size, 0.0)
    carried, sent, broken = [], [], []
    for r in range(h):
        block = torch.diag(middle[r]) + torch.diag(right[r, :-1], 1) + torch.diag(left[r, 1:], -1)
        rhs = known[r]
        if r:
            block = block - up[r][:, None] * carried[-1]
            rhs = rhs - up[r] * sent[-1]
        both, info = torch.linalg.solve_ex(block, torch.cat([torch.diag(down[r]), rhs[:, None]], 1))
        carried.append(both[:, :w])
        sent.append(both[:, w])
        broken.append(info)
    if bool(torch.stack(broken).any()):
        raise ValueError("elastic_wave: the equations have no one solution; give the tissue a loss with stiffness=")  # fmt: skip
    out = [sent[-1]]
    for r in range(h - 2, -1, -1):
        out.append(sent[r] - torch.mv(carried[r], out[-1]))
    return torch.stack(out[::-1])


def _rim(solid: Any) -> Any:
    """The outermost two cells of the object, seen from outside."""
    from torch.nn import functional as F

    wide = F.max_pool2d((~solid)[None, None].float(), 5, 1, 2)[0, 0] > 0
    return solid & wide


def shear_wave(
    maps: TissueMaps, *, frequency: float = 60.0, amplitude_um: float = 20.0, driver: str = "all",
    density: float = 1000.0, stiffness: Mapping[str, tuple[float, float]] | None = None,
) -> Wave:  # fmt: skip
    """The wave of ``frequency`` Hz in one slice, in complex128 on the device of ``maps``. ``driver`` (of :data:`DRIVERS`) names the
    part of the outer rim that moves by ``amplitude_um``. ``record["stiffness"]`` lists the modulus of each tissue."""
    import torch

    one_slice(maps, "elastic_wave")
    if driver not in DRIVERS:
        raise ValueError(f"elastic_wave: no driver {driver!r}; known: {sorted(DRIVERS)}")
    if not (frequency > 0 and amplitude_um > 0 and density > 0):
        raise ValueError("elastic_wave: frequency, amplitude_um and density must be positive")
    solid = maps.pd > 0
    solid |= maps.labels == maps.label_names.index("bone")
    refuse_unknown(maps, stiffness, "elastic_wave")
    held = {name: modulus(name, frequency, stiffness) for name in present(maps, solid)}
    if not held:
        raise ValueError("elastic_wave: the slice is empty")
    row = [complex(held[n].storage, held[n].loss) if n in held else 0j for n in maps.label_names]
    values = torch.tensor(row, dtype=torch.complex128, device=maps.pd.device)
    g = torch.where(solid, values[maps.labels.long()], 0.0)
    (h, w), step = maps.pd.shape, [f / n for f, n in zip(maps.fov_mm, maps.pd.shape, strict=True)]
    # In fluid, whose loss is as large as its storage, the wave dies within a cell or two whatever the grid.
    carried = [m.storage for m in held.values() if m.storage > m.loss]
    shortest = 1e3 * math.sqrt(min(carried, default=math.inf) / density) / frequency
    if shortest < 6 * max(step):
        raise ValueError(
            f"elastic_wave: a wave of {shortest:.1f} mm needs cells below {shortest / 6:.1f} mm, not {max(step):.1f}; "
            "render with a larger matrix or lower the frequency"
        )
    y, x = torch.meshgrid(*(torch.arange(n, device=g.device) for n in (h, w)), indexing="ij")
    where = solid.nonzero().double()
    centre = where.mean(0)
    x, y = (x - centre[1]) * step[1], (y - centre[0]) * step[0]
    r = torch.hypot(x, y).clamp_min(1e-9)
    moved = _rim(solid) & DRIVERS[driver](x / r, y / r)
    # The rows and columns of air hold no equation.
    box = tuple(slice(int(a), int(b) + 1) for a, b in torch.stack(where.aminmax(dim=0)).T.tolist())
    u = torch.zeros_like(g)
    u[box] = _solve(g[box], moved[box], amplitude_um, (step[0] * 1e-3, step[1] * 1e-3),
               density * (2 * math.pi * frequency) ** 2)  # fmt: skip
    record = {
        "simulated": "SIMULATED", "frequency_hz": frequency, "driver": driver, "amplitude_um": amplitude_um, "density": density,
        "stiffness": {name: vars(m) for name, m in held.items()},
    }  # fmt: skip
    u = torch.where(solid, u, 0.0)
    return Wave(u.to(torch.complex64), g.real.float(), g.imag.float(), frequency, density, record)


def phase_seen(wave: Wave, encoding: MotionEncoding, offsets: int) -> Any:
    """``(offsets, h, w)`` radians of the positive gradient, at ``offsets`` starts spread evenly over a period of the wave."""
    import torch

    if offsets < 3:
        raise ValueError(f"elastic_wave: a harmonic needs 3 offsets or more, got {offsets}")
    turn = torch.arange(offsets, device=wave.storage.device) * (2 * math.pi / offsets)
    e = encoding.radians_per_um(wave.frequency)
    return (torch.polar(torch.ones_like(turn), turn)[:, None, None] * wave.displacement_um * e).real


@dataclass(frozen=True)
class Elastography:
    """``kspace`` complex64 ``(offset, sign, coil, ny, nx)``, the positive gradient first; ``wave`` is the truth and ``encoding`` what
    the phase means. ``voxel_mm`` is ``(y, x)``."""

    kspace: Any
    wave: Wave
    encoding: MotionEncoding
    voxel_mm: tuple[float, float]
    record: dict
    simulated: bool = True


def acquire_elastography(
    seq: Any, maps: TissueMaps, scanner: Any, wave: Wave, *, matrix: tuple[int, int],
    noise_seed: int | None, encoding: MotionEncoding | None = None, offsets: int = 4, **options: Any,
) -> Elastography:  # fmt: skip
    """Play ``seq``, a Cartesian gradient echo, twice per offset. The phase of the wave is laid on the signal as it is
    received, so the gradients that make it are not in ``seq``: its echo time must leave them room, or the scan is refused.
    ``options`` go to ``play``."""
    import torch

    encoding = MotionEncoding() if encoding is None else encoding
    needs = encoding.duration_ms(wave.frequency)
    shortest = 1e3 * min(e.te_s for e in seq.timeline())
    if shortest < needs:
        raise ValueError(
            f"elastic_wave: {encoding.cycles} periods of the gradient last {needs:.1f} ms and the echo time is {shortest:.1f} ms"
        )
    if wave.displacement_um.shape != maps.pd.shape:
        raise ValueError("elastic_wave: the wave is not on the grid of the maps")
    phase = phase_seen(wave, encoding, offsets)
    both = torch.stack([phase, -phase], 1).flatten(0, 1)
    signal, played = play_factors(seq, maps, scanner, torch.polar(torch.ones_like(both), both), matrix=matrix,
                             noise_seed=noise_seed, **options)  # fmt: skip
    k = cartesian(signal, played.k, matrix, maps.fov_mm).unflatten(0, (offsets, 2))
    voxel = (maps.fov_mm[0] / matrix[0], maps.fov_mm[1] / matrix[1])
    record = {**wave.record, "offsets": offsets, "encoding": vars(encoding), "patient": maps.record}
    return Elastography(k, wave, encoding, voxel, record)


def stiffness_map(
    scan: Elastography, *, mask: Any = None, smooth: float = 1.0, average: int = 5
) -> dict[str, Any]:  # fmt: skip
    """The maps of ``elastography.invert`` from a scan, and ``displacement_um``. ``mask`` ``(ny, nx)`` guides the unwrapping."""
    import torch

    from spectramr_io.elastography import invert, wave_harmonic

    image = centred_image(scan.kspace)
    phase = 0.5 * torch.angle((image[:, 0] * image[:, 1].conj()).sum(1))
    # Half a turn of the difference is a quarter of the phase: unwrap what was measured, then halve it.
    harmonic = 0.5 * wave_harmonic(2 * phase, mask=mask)
    u = harmonic / complex(scan.encoding.radians_per_um(scan.wave.frequency))
    out = invert(u, scan.voxel_mm, frequency=scan.wave.frequency, density=scan.wave.density,
                 smooth=smooth, average=average)  # fmt: skip
    return {**out, "displacement_um": u}
