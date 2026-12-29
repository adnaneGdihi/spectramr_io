r"""The proton spin systems of brain metabolites and what a PRESS sequence makes of them. SIMULATED.

:func:`press_lines` follows the density matrix of one molecule through ideal pulses, :math:`90 - TE_1/2 - 180 - TE/2 - 180 - TE_2/2`,
under the whole Hamiltonian (chemical shifts and scalar couplings, strong coupling included) and returns the lines of the free
induction decay that starts at the echo. A singlet keeps its phase; the doublet of lactate turns over at ``TE = 1/J`` = 144 ms and stands
upright at ``2/J``. With ``te1 = te2 = 0`` it is a hard pulse.

:data:`SPINS` are the values of Govindaraju et al., NMR Biomed. 13:129 (2000), as the metabolite files of FID-A state them: recalled
through those, the paper's table was not read, so ``assumption``. Lactate's coupling was read in 10.1002/mrm.29051.

The pulses are ideal: no displacement of the voxel by the chemical shift, so none of the loss that it costs coupled spins.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

__all__ = ["SPINS", "WATER_PPM", "Edit", "SpinSystem", "press_lines"]

#: Water on the scale of the shifts, ppm: ``TissueMaps.ppm`` counts from here.
WATER_PPM = 4.65
#: Lines weaker than this share of a proton are left out, and lines closer than this in Hz are one.
_WEAK, _CLOSE_HZ = 1e-4, 0.01


@dataclass(frozen=True)
class SpinSystem:
    """``ppm`` of each spin, ``couplings`` ``(i, j, J in Hz)``, and how many alike a molecule has: three uncoupled protons of a methyl
    group are one spin with ``copies=3``."""

    ppm: tuple[float, ...]
    couplings: tuple[tuple[int, int, float], ...] = ()
    copies: int = 1


SPINS: dict[str, tuple[SpinSystem, ...]] = {
    "NAA": (
        SpinSystem((2.008,), copies=3),
        SpinSystem((4.3817, 2.6727, 2.4863), ((0, 1, 3.861), (0, 2, 9.821), (1, 2, -15.592))),
    ),
    "Cr": (SpinSystem((3.027,), copies=3), SpinSystem((3.913,), copies=2)),
    "Cho": (SpinSystem((3.208,), copies=9),),
    "mI": (
        SpinSystem(
            (3.5217, 4.0538, 3.5217, 3.6144, 3.2690, 3.6144),
            ((0, 1, 2.889), (0, 5, 9.998), (1, 2, 3.006), (2, 3, 9.997), (3, 4, 9.485), (4, 5, 9.482)),
        ),
    ),
    "Glu": (
        SpinSystem(
            (3.7433, 2.0375, 2.1200, 2.3378, 2.3520),
            ((0, 1, 7.331), (0, 2, 4.651), (1, 2, -14.849), (1, 3, 6.413), (1, 4, 8.406),
             (2, 3, 8.478), (2, 4, 6.875), (3, 4, -15.915)),
        ),
    ),
    "Gln": (
        SpinSystem(
            (3.7530, 2.1290, 2.1090, 2.4320, 2.4540),
            ((0, 1, 5.847), (0, 2, 6.500), (1, 2, -14.504), (1, 3, 9.165), (1, 4, 6.347),
             (2, 3, 6.324), (2, 4, 9.209), (3, 4, -15.371)),
        ),
    ),
    # After Near et al. 2013, recalled as the others: assumption.
    "GABA": (
        SpinSystem(
            (3.0128, 3.0128, 1.8890, 1.8890, 2.2840, 2.2840),
            ((0, 1, -12.021), (0, 2, 5.372), (0, 3, 7.127), (1, 2, 10.578), (1, 3, 6.982), (2, 3, -13.121),
             (2, 4, 7.755), (2, 5, 7.432), (3, 4, 6.173), (3, 5, 7.933), (4, 5, -10.744)),
        ),
    ),
    "Lac": (SpinSystem((4.0974, 1.3142, 1.3142, 1.3142), ((0, 1, 6.933), (0, 2, 6.933), (0, 3, 6.933))),),
}  # fmt: skip


@dataclass(frozen=True)
class Edit:
    """Two editing pulses, a quarter of the echo time before and after the second refocusing pulse. Each turns a spin by half a turn at
    ``ppm`` and by a share ``exp(-4 ln 2 (d / width_hz)^2)`` of it at ``d`` Hz from there; crushers around it keep what does not
    change its order of coherence."""

    ppm: float
    width_hz: float


_HALF = {
    "x": np.array([[0, 0.5], [0.5, 0]], complex),
    "y": np.array([[0, -0.5j], [0.5j, 0]]),
    "z": np.diag([0.5, -0.5]).astype(complex),
}


def _operators(size: int) -> dict[str, list[Any]]:
    """The spin operators of each of ``size`` spins on their product space."""
    eye = lambda n: np.eye(2**n)  # noqa: E731
    return {
        a: [np.kron(np.kron(eye(i), half), eye(size - 1 - i)) for i in range(size)]
        for a, half in _HALF.items()
    }


def _crushed(system: SpinSystem, f0_mhz: float, edit: Edit, ops: dict, v: Any) -> Any:
    """The editing pulse on a density matrix in the basis ``v``."""
    size = len(system.ppm)
    turn = np.eye(2**size, dtype=complex)
    for ppm, x in zip(system.ppm, ops["x"], strict=True):
        share = np.exp(-4 * np.log(2) * ((ppm - edit.ppm) * f0_mhz / edit.width_hz) ** 2)
        half = np.pi * share / 2
        turn = turn @ (np.cos(half) * np.eye(2**size) - 2j * np.sin(half) * x)
    level = np.rint(np.diag(sum(ops["z"])).real + size / 2).astype(int)
    order = level[:, None] - level[None, :]

    def pulse(rho: Any) -> Any:
        rho, out = v @ rho @ v.conj().T, np.zeros_like(rho)
        for p in range(-size, size + 1):
            out += (turn @ (rho * (order == p)) @ turn.conj().T) * (order == p)
        return v.conj().T @ out @ v

    return pulse


@lru_cache(maxsize=256)
def press_lines(
    system: SpinSystem, f0_mhz: float, te1_ms: float = 0.0, te2_ms: float = 0.0, edit: Edit | None = None
) -> tuple[Any, Any]:
    """``(Hz from water, complex amplitude)`` of the lines at the echo, one proton counting 1 at ``te = 0``; ppm grows with the
    frequency and the decay turns as ``exp(+2 pi i f t)``. No relaxation."""
    size = len(system.ppm)
    ops = _operators(size)
    shift = [(p - WATER_PPM) * f0_mhz for p in system.ppm]
    h = sum(s * z for s, z in zip(shift, ops["z"], strict=True))
    for i, j, coupling in system.couplings:
        h = h + coupling * sum(ops[a][i] @ ops[a][j] for a in "xyz")
    energy, v = np.linalg.eigh(h)
    turn = lambda m: v.conj().T @ m @ v  # noqa: E731
    fx, fy = turn(sum(ops["x"])), turn(sum(ops["y"]))
    # A half turn of every spin about x: the product of 2 I_x, up to a phase that cancels.
    flip = turn(np.fliplr(np.eye(2**size)).astype(complex))
    gap = energy[None, :] - energy[:, None]
    wait = lambda rho, ms: rho * np.exp(2j * np.pi * gap * ms * 1e-3)  # noqa: E731
    rho = wait(fx, te1_ms / 2)
    if edit is None:
        rho = wait(flip @ rho @ flip, (te1_ms + te2_ms) / 2)
        rho = wait(flip @ rho @ flip, te2_ms / 2)
    else:
        apart = (te1_ms + te2_ms) / 4
        pulse = _crushed(system, f0_mhz, edit, ops, v)
        rho = pulse(wait(flip @ rho @ flip, apart))
        rho = wait(flip @ wait(rho, apart) @ flip, apart)
        rho = wait(pulse(rho), te2_ms / 2 - apart)
    amplitude = (rho * (fx + 1j * fy).T).ravel() * 2.0 ** (2 - size) * system.copies
    keep = np.abs(amplitude) > _WEAK
    bins, where = np.unique(np.round(gap.ravel()[keep] / _CLOSE_HZ), return_inverse=True)
    total = np.zeros(len(bins), complex)
    np.add.at(total, where, amplitude[keep])
    return bins * _CLOSE_HZ, total
