"""Imperfections of a scanner that the reconstruction does not know about.

``ScannerCondition(errors=ScannerErrors(...))``: gradient delays per axis, eddy currents, rigid
motion with one pose per excitation, the slice profile of the RF pulses and fat suppression. The
trajectory a play returns stays the nominal one, so the errors show up as artefacts.

The values are inputs; none of them is measured here and the result is SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io import _native
from spectramr_io._kept import Kept
from spectramr_io.fat_pulse import FatPulse
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_line_terms import FieldDrift, active_terms, checked_terms
from spectramr_io.tissue_maps import fat_cells, total_ppm

__all__ = [
    "SLICE_PROFILES",
    "Motion",
    "ScannerErrors",
    "as_played",
    "excitations",
    "field_at",
    "held_at",
    "moved_fields",
    "profile_scales",
]

_EXCITATIONS = Kept(8)


@dataclass(frozen=True)
class Motion:
    """One pose per excitation, ``(T, 3)`` each: a right-handed rotation about x, then y, then z
    through the isocentre (degrees), then a translation (mm) along x, y, z."""

    translation_mm: Any
    rotation_deg: Any


@dataclass(frozen=True)
class ScannerErrors:
    """``gradient_delay_us`` delays the x, y and z gradients against RF and ADC. ``eddy`` holds
    ``(amplitude, tau_ms)``: the gradient falls short of the commanded one by
    ``sum a int dG/dt exp(-(t - t')/tau) dt'``. ``motion`` moves the object between excitations,
    the fields and coils stay with the scanner. ``slice_profile`` is one of ``SLICE_PROFILES``; a
    profile other than uniform is integrated in ``slice_bins`` bins over ``slice_extent`` slice
    thicknesses. ``fat_suppression`` is the share of the fat signal removed, or a ``FatPulse``. With eddy currents
    each repetition leaves a slightly different gradient moment; coherences closer than
    ``eddy_merge_per_m`` cycles/m are simulated as one. ``gradient_nonlinearity`` bends the
    encoding of each gradient axis (``scanner_gradients``). ``eddy_cross``, ``eddy_b0`` and ``field_drift``
    are those of ``scanner_line_terms``, which ``scan_volume`` serves. ``gradient_scale_error`` is how much stronger, relative,
    the x, y and z gradients are than the file asks for (``gradient_gain``)."""

    gradient_delay_us: tuple[float, float, float] = (0.0, 0.0, 0.0)
    eddy: tuple[tuple[float, float], ...] = ()
    motion: Motion | None = None
    slice_profile: str = "uniform"
    fat_suppression: float | FatPulse = 0.0
    slice_bins: int = 15
    slice_extent: float = 3.0
    eddy_merge_per_m: float = 0.05
    gradient_nonlinearity: GradientNonlinearity | None = None
    eddy_cross: tuple[tuple[str, str, float, float], ...] = ()
    eddy_b0: tuple[tuple[str, float, float], ...] = ()
    field_drift: FieldDrift | None = None
    gradient_scale_error: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        scale = tuple(float(v) for v in self.gradient_scale_error)
        if len(scale) != 3 or not all(abs(v) <= 0.5 for v in scale):
            raise ValueError(
                f"gradient_scale_error needs three relative errors within 0.5, got {scale}"
            )
        object.__setattr__(self, "gradient_scale_error", scale)
        delay = tuple(float(v) for v in self.gradient_delay_us)
        eddy = tuple((float(a), float(t)) for a, t in self.eddy)
        if len(delay) != 3 or not all(math.isfinite(v) for v in delay):
            raise ValueError(f"gradient_delay_us needs three finite numbers, got {delay}")
        if not all(math.isfinite(a) and t > 0 for a, t in eddy):
            raise ValueError(f"eddy holds (amplitude, tau_ms) with tau_ms > 0, got {eddy}")
        if self.slice_profile not in SLICE_PROFILES:
            raise ValueError(
                f"unknown slice_profile {self.slice_profile!r}; known: {sorted(SLICE_PROFILES)}"
            )
        if self.motion is not None and not isinstance(self.motion, Motion):
            raise TypeError(f"motion must be a Motion, got {type(self.motion).__name__}")
        g = self.gradient_nonlinearity
        if g is not None and not isinstance(g, GradientNonlinearity):
            raise TypeError(f"gradient_nonlinearity: expected a GradientNonlinearity, got {g!r}")
        fat = self.fat_suppression
        if not isinstance(fat, FatPulse) and not 0.0 <= fat <= 1.0:
            raise ValueError(f"fat_suppression must be in [0, 1], got {self.fat_suppression}")
        if not isinstance(self.slice_bins, int) or self.slice_bins < 1:
            raise ValueError(f"slice_bins must be a positive int, got {self.slice_bins!r}")
        if not 1.0 <= self.slice_extent <= 10.0:
            raise ValueError(f"slice_extent must be in [1, 10], got {self.slice_extent}")
        if not 1e-3 <= self.eddy_merge_per_m <= 1.0:
            raise ValueError(f"eddy_merge_per_m must be in [0.001, 1], got {self.eddy_merge_per_m}")
        object.__setattr__(self, "gradient_delay_us", delay)
        object.__setattr__(self, "eddy", eddy)
        for name, terms in checked_terms(self).items():
            object.__setattr__(self, name, terms)

    def beyond_scan(self) -> list[str]:
        """The errors a closed-form scan cannot show, by name."""
        out = []
        if any(self.gradient_delay_us):
            out.append("gradient_delay_us")
        if any(a for a, _ in self.eddy):
            out.append("eddy")
        if _moving(self.motion):
            out.append("motion")
        if self.slice_profile != "uniform":
            out.append("slice_profile")
        g = self.gradient_nonlinearity
        if g is not None and not g.linear():
            out.append("gradient_nonlinearity")
        if any(self.gradient_scale_error):
            out.append("gradient_scale_error")
        return out + active_terms(self)

    def refuse_line_terms(self) -> None:
        """Raises on terms that the scan at hand would leave out."""
        if any(self.gradient_scale_error):
            raise ValueError(
                "gradient_scale_error: served by scan, play, play_volume and scan_volume, not by this scan"
            )
        if names := active_terms(self):
            also = " and scan" if names == ["field_drift"] else ""
            raise ValueError(f"{', '.join(names)}: served by scan_volume{also}, not by this scan")

    def active(self) -> bool:
        """False for an error object that changes nothing."""
        return bool(self.beyond_scan()) or self.fat_suppression != 0.0


def _pose_table(motion: Motion) -> Any:
    """``(T, 6)`` float64: translation then rotation."""
    import numpy as np

    t = np.asarray(motion.translation_mm, dtype=np.float64)
    r = np.asarray(motion.rotation_deg, dtype=np.float64)
    if t.ndim != 2 or t.shape[1:] != (3,) or r.shape != t.shape:
        raise ValueError(f"motion needs two (T, 3) arrays, got {t.shape} and {r.shape}")
    out = np.concatenate([t, r], axis=1)
    if not np.isfinite(out).all():
        raise ValueError("motion holds a non-finite value")
    return out


def _moving(motion: Motion | None) -> bool:
    return motion is not None and bool(_pose_table(motion).any())


def excitations(seq: Any) -> int:
    """The number of excitations of ``seq``, which is the ``T`` a ``Motion`` needs."""
    roles = _native.sequence_pulse_roles
    return _EXCITATIONS.of(seq.native, None, lambda: sum(e for e, _ in roles(seq.native)))


def rotation(rotation_deg: Any) -> Any:
    """``R = Rz Ry Rx`` float64 of angles in degrees."""
    import numpy as np

    out = np.eye(3)
    for axis, angle in enumerate(rotation_deg):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        i, j = (axis + 1) % 3, (axis + 2) % 3
        r = np.eye(3)
        r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
        out = r @ out
    return out


def rotations(rotation_deg: Any) -> Any:
    """:func:`rotation` of every row of ``(n, 3)`` degrees at once, to the rounding of cos and sin."""
    import numpy as np

    a = np.radians(np.asarray(rotation_deg, dtype=np.float64))
    (cx, cy, cz), (sx, sy, sz) = np.cos(a).T, np.sin(a).T
    rows = (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )
    return np.stack([np.stack(row, -1) for row in rows], -2)


def poses(motion: Motion | None, seq: Any) -> tuple[list[tuple[Any, Any]], list[int]]:
    """The distinct ``(R, d_mm)`` of ``motion`` and the one each excitation takes; empty for a
    still object."""
    import numpy as np

    if not _moving(motion):
        return [], []
    table = _pose_table(motion)
    want = excitations(seq)
    if len(table) != want:
        raise ValueError(f"motion needs one pose per excitation, {want}, got {len(table)}")
    distinct, index = np.unique(table, axis=0, return_inverse=True)
    out = [(rotation(v[3:]), v[:3]) for v in distinct]
    return out, [int(i) for i in index.reshape(-1)]


def held_at(scanner: Any, seq: Any, pose: Sequence[float]) -> Any:
    """``scanner`` for a play of ``seq`` with the object at ``pose``, ``(tx mm, ty mm, rz deg)``,
    throughout. At rest it is ``scanner`` itself."""
    import numpy as np

    if not any(pose):
        return scanner
    n = excitations(seq)
    motion = Motion(np.tile([pose[0], pose[1], 0.0], (n, 1)), np.tile([0.0, 0.0, pose[2]], (n, 1)))
    errors = ScannerErrors() if scanner.errors is None else scanner.errors
    return replace(scanner, errors=replace(errors, motion=motion))


def turns(motion: Motion | None) -> str | None:
    """How ``motion`` turns the object: ``in_plane``, ``any`` or, not at all, None."""
    x, y, z = _pose_table(motion)[:, 3:].any(0) if _moving(motion) else (0, 0, 0)
    return "any" if x or y else "in_plane" if z else None


def as_played(maps: Any, share: float | FatPulse) -> Any:
    """``maps`` as a scan takes them: the proton density of fat reduced by ``share``, then the field of
    the tissue added to the chemical shift. The suppression is an ideal spectral one: its pulse, its recovery and
    water it may also touch are not modelled."""
    import torch

    if isinstance(share, FatPulse):
        raise ValueError(
            "a FatPulse is served by scan, play, play_volume and scan_volume, not by this scan; give a "
            "share as fat_suppression"
        )
    if share != 0.0:
        maps = replace(maps, pd=maps.pd * torch.where(fat_cells(maps), 1.0 - share, 1.0))
    if getattr(maps, "b0_hz", None) is not None:
        maps = replace(maps, ppm=total_ppm(maps), b0_hz=None)
    return maps


def _signed(x: Any, on: Any) -> Any:
    """``|x|`` with the sign of its part in phase with ``on``, the value on resonance."""
    import numpy as np

    return np.where((x * np.conj(on)).real < 0, -1.0, 1.0) * np.abs(x)


def _small_tip(pulse: dict, f_hz: Any) -> Any:
    """``B(f) / B(0)``, the Fourier transform of the envelope about the effective rotation."""
    import numpy as np

    b = (pulse["re"] + 1j * pulse["im"]) * pulse["dt_s"]
    on = b.sum()
    if not abs(on) > 1e-9 * np.abs(b).sum():
        raise ValueError("slice_profile 'small_tip': a pulse has no flip on resonance")
    at = np.exp(2j * np.pi * np.outer(f_hz, pulse["t_s"])) @ b
    return _signed(at, on) / abs(on)


def _bloch(pulse: dict, f_hz: Any) -> Any:
    """The rotation angle of each frequency over that on resonance, from the product of the
    rotations of the RF samples (Cayley-Klein)."""
    import numpy as np

    if pulse["flip_deg"] > 180.5:
        raise ValueError("slice_profile 'bloch': flip angles above 180 degrees are not handled")
    f = np.concatenate([[0.0], f_hz])
    a, b = np.ones(f.size, complex), np.zeros(f.size, complex)
    for re, im, dt in zip(pulse["re"], pulse["im"], pulse["dt_s"], strict=True):
        size = np.sqrt(re * re + im * im + f * f)
        half = np.pi * dt * size
        s = np.sin(half) / np.where(size > 0, size, 1.0)
        aj, bj = np.cos(half) - 1j * f * s, -1j * (re + 1j * im) * s
        a, b = aj * a - np.conj(bj) * b, bj * a + np.conj(aj) * b
    # Without the precession before and after the effective rotation, which the gradient moments
    # of the sequence carry.
    before = 0.5 * pulse["dt_s"][0] - pulse["t_s"][0]
    after = pulse["t_s"][-1] + 0.5 * pulse["dt_s"][-1]
    b = b * np.exp(1j * np.pi * f * (before - after))
    angle = 2.0 * np.arcsin(np.clip(_signed(b, b[0]), -1.0, 1.0))
    if not angle[0] > 1e-9:
        raise ValueError("slice_profile 'bloch': a pulse has no flip on resonance")
    return angle[1:] / angle[0]


#: The profile of a pulse at off-resonances ``gz z``; ``uniform`` computes none.
SLICE_PROFILES = {"uniform": None, "small_tip": _small_tip, "bloch": _bloch}


def profile_scales(seq: Any, profile: str, z_mm: Any) -> Any:
    """``(n_z, n_pulse)`` flip angles at ``z_mm`` from the slice centre over the nominal ones.
    A pulse without a z gradient keeps 1 everywhere."""
    import numpy as np

    method = SLICE_PROFILES[profile]
    z = np.asarray(z_mm, dtype=np.float64)
    pulses = _native.sequence_pulses(seq.native)
    out = np.ones((z.size, len(pulses)))
    selective = False
    seen: dict = {}
    for i, pulse in enumerate(pulses):
        if method is None or pulse["gz"] == 0.0:
            continue
        if pulse["gz_spread"] > 0.01 * abs(pulse["gz"]):
            raise ValueError(f"slice_profile: the z gradient under RF pulse {i} is not constant")
        # A train repeats its pulses: one integration each, whatever their number.
        key = (
            pulse["gz"],
            pulse["flip_deg"],
            *(pulse[n].tobytes() for n in ("re", "im", "t_s", "dt_s")),
        )
        if key not in seen:
            seen[key] = method(pulse, pulse["gz"] * z * 1e-3)
        out[:, i] = seen[key]
        selective = True
    if method is not None and not selective:
        raise ValueError(f"slice_profile {profile!r}: no RF pulse of the sequence has a z gradient")
    return out


def field_at(field: Any, at: Any, grid: tuple) -> Any:
    """``field`` ``(n, L, h, w)`` at the points ``at`` ``(P, 3, m)`` mm: ``(P, n, m)``, linear
    between the cells and held at the edge values outside them. ``grid`` is ``(os, matrix, fov_mm,
    os_z, nz, voxel_z_mm, z0_mm)``."""
    import torch

    os, (ny, nx), fov, os_z, nz, dz, z0 = grid
    depth, h, w = field.shape[-3:]

    def unit(index: Any, n: int) -> Any:
        return 2.0 * index / (n - 1) - 1.0 if n > 1 else index * 0.0

    x = unit((at[:, 0] / fov[1] * nx + nx // 2 + 0.5) * os - 0.5, w)
    y = unit((at[:, 1] / fov[0] * ny + ny // 2 + 0.5) * os - 0.5, h)
    z = unit(((at[:, 2] - z0) / dz + nz // 2 + 0.5) * os_z - 0.5, depth)
    points = torch.stack([x, y, z], dim=-1)[None, :, None].to(torch.float32)
    out = torch.nn.functional.grid_sample(
        field[None], points, mode="bilinear", padding_mode="border", align_corners=True
    )
    return out[0, :, :, 0].movedim(1, 0)


def moved_fields(field: Any, where: Any, moves: Sequence[tuple[Any, Any]], grid: tuple) -> Any:
    """``field`` ``(n, L, h, w)`` as the cells at ``where`` ``(3, h, w)`` see it in each pose of
    ``moves``: ``(P, n, h, w)``. ``grid`` is that of ``field_at``."""
    import numpy as np
    import torch

    def stacked(i: int) -> Any:
        return torch.as_tensor(np.stack([m[i] for m in moves])).to(where.device, where.dtype)

    at = torch.einsum("pab,bhw->pahw", stacked(0), where) + stacked(1)[:, :, None, None]
    return field_at(field, at.flatten(2), grid).unflatten(2, tuple(where.shape[1:]))
