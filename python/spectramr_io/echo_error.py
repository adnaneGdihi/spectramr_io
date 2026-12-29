"""An echo that is not in the centre of k-space and a scan whose phase is anyone's guess. SIMULATED.

``ScannerCondition(echo=EchoError(shift=(11, 0, 0), phase_seed=1))``. A moment that the gradients leave at every readout, or a
window that opens early or late, puts the echo beside the centre of the matrix. The image then has a phase that rises along
that axis, by ``2 pi shift / fov``: 0.08 to 0.29 rad/mm were seen on scanners of 0.05 to 0.3 T, which is 3 to 11 samples of
240 mm. The magnitude changes where the shift cuts k-space off on one side. Each repeat of a scan may also have a
constant phase of its own, which adds up to nothing in an average of complex images.

A shift along z turns each layer as a whole; use a few layers per partition if the dephasing across it matters. The shift is
that of a moment, without the time that a late window also adds; ``ScannerErrors.gradient_delay_us`` has the
gradients late and follows them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = ["EchoError"]


@dataclass(frozen=True)
class EchoError:
    """``shift`` is by how many samples the echo comes late along x, y and z, in steps of k-space ``1 / fov`` (of the slab along
    z). ``phase_seed`` draws one phase for the scan, uniform over the circle, and with ``per_repeat`` one for every time a line is read
    again (by the labels ``REP`` and ``AVG`` where the file sets them)."""

    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    phase_seed: int | None = None
    per_repeat: bool = False

    def __post_init__(self) -> None:
        shift = tuple(float(v) for v in self.shift)
        if len(shift) != 3 or not all(map(math.isfinite, shift)):
            raise ValueError(f"EchoError.shift needs three finite numbers, got {self.shift!r}")
        object.__setattr__(self, "shift", shift)
        seed = self.phase_seed
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64
        ):
            raise ValueError(
                f"EchoError.phase_seed must be an int in [0, 2**64) or None, got {seed!r}"
            )
        if self.per_repeat and seed is None:
            raise ValueError("EchoError.per_repeat draws phases and needs a phase_seed")

    def phases(self, repeat: np.ndarray) -> np.ndarray:
        """The phase in rad of every readout, from the count of its repeat."""
        if self.phase_seed is None:
            return np.zeros(len(repeat))
        distinct, of = np.unique(repeat if self.per_repeat else 0 * repeat, return_inverse=True)
        seeds = (
            _native.derive_seed(self.phase_seed, "echo_phase", [str(int(r))]) for r in distinct
        )
        drawn = [np.random.default_rng(s).uniform(-math.pi, math.pi) for s in seeds]
        return np.array(drawn)[of.reshape(-1)]


def echoed(seq: Any, maps: Any, scanner: Any, shift: tuple[float, float, float], kw: dict) -> Any:
    """``scanner`` with the moment that brings the echo ``shift`` samples late as a phase of its coils, for a scan of ``maps``
    (or layers) with the arguments ``kw``: a moment common to all readouts is one more factor of the receive field."""
    import torch

    from spectramr_io.scanner_fields import positions
    from spectramr_io.scanner_twin import object_coils
    from spectramr_io.scanner_volume import _coils, slab_layout

    threads, volume = kw.get("threads"), "slab_mm" in kw
    if not volume and shift[2]:
        raise ValueError(
            "EchoError: a shift along z needs partitions; use scan_volume or play_volume"
        )
    if volume:
        matrix = tuple(int(n) for n in kw["matrix"])
        layers, _, _, z, _ = slab_layout(
            seq, maps, scanner, matrix, kw["slab_mm"], kw.get("offset_mm", 0.0)
        )
        first = layers[0]
        coils = _coils(scanner, first, (len(layers), *first.pd.shape), matrix[1:], threads)
        fov = (first.fov_mm[1], first.fov_mm[0], float(kw["slab_mm"]))
    else:
        first, z = getattr(maps, "layers", [maps])[0], [0.0]
        nx = kw["matrix"][1] if "matrix" in kw else len(seq.timeline()[0].k)
        matrix = (1, first.pd.shape[0] * nx // first.pd.shape[1], nx)
        coils = object_coils(scanner, first, matrix[1:], threads)[:, None]
        fov = (first.fov_mm[1], first.fov_mm[0], 1.0)
    cells, on = tuple(first.pd.shape), first.pd.device
    grid: Any = (cells, matrix[1:], first.fov_mm)
    x, y = positions(*grid, device=on)[:2]
    turns = shift[0] / fov[0] * x + shift[1] / fov[1] * y
    turns = turns + shift[2] / fov[2] * torch.tensor(z, dtype=x.dtype, device=on)[:, None, None]
    phase = 2.0 * math.pi * (turns - torch.round(turns))
    coils = coils * torch.polar(torch.ones_like(phase), phase)
    coils = (coils if volume else coils[:, 0]).to(torch.complex64).contiguous()
    return replace(scanner, coil_maps=coils, coil_seed=None)
