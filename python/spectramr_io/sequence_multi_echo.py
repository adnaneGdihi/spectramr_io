"""The ``dixon`` family: two or three gradient echoes after every excitation, for the separation of water and fat."""

from __future__ import annotations

import math
from collections.abc import Sequence

from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.sequence_blocks import Writer, until
from spectramr_io.sequence_options import choice, dummy_count, flip_angle, raster
from spectramr_io.sequence_parts import PREPHASE_US, partition_count
from spectramr_io.sequence_registry import family

__all__ = ["dixon_echo_times"]

#: Between the methylene line of fat and water: assumption, the ``labelled_head.FAT_PPM`` of this library.
FAT_PPM = -3.4


def dixon_echo_times(
    field_t: float, echoes: int = 2, *, earliest_ms: float = 0.0, fat_ppm: float = FAT_PPM
) -> tuple[float, ...]:
    """The first ``echoes`` times in ms from ``earliest_ms`` at which fat is against or with water in turn,
    beginning against it, on the raster of 0.01 ms."""
    if echoes not in (2, 3):
        raise ValueError(f"echoes must be 2 or 3, got {echoes!r}")
    if not (field_t > 0 and fat_ppm and earliest_ms >= 0):
        raise ValueError("dixon_echo_times needs a positive field, a shift and earliest_ms from 0")
    half = 500.0 / abs(fat_ppm * GAMMA_MHZ_T * field_t)  # ms for half a turn
    first = 2 * math.ceil((earliest_ms / half - 1) / 2 - 1e-9) + 1
    return tuple(round((max(first, 1) + i) * half, 2) for i in range(echoes))


@family(lines=True)
def _dixon(
    w: Writer, *, tr_ms: float, te_ms: Sequence[float], flip_deg: float, readout: str = "flyback",
    dummies: int | None = None, rf_spoil_deg: float = 117.0, partitions: int | None = None,
) -> None:  # fmt: skip
    """``gradient_echo`` with two or three echoes at ``te_ms`` (``dixon_echo_times`` gives those of a field). The label
    ``ECO`` is the echo. ``readout="flyback"`` reads all in one direction, ``"bipolar"`` in turn, which
    allows shorter spacings and shifts off-resonant spins to either side."""
    choice("readout", readout, ("bipolar", "flyback"))
    tr, tes = raster("tr_ms", tr_ms), [raster("te_ms", t) for t in te_ms]
    if len(tes) not in (2, 3) or sorted(set(tes)) != tes:
        raise ValueError(f"te_ms must be two or three rising times, got {list(te_ms)}")
    flip, skip = flip_angle("flip_deg", flip_deg, 90.0), dummy_count(dummies, tr_ms)
    nz, ny, dwell = partition_count(partitions), len(w.rows), w.g.dwell_us
    # Sample nx // 2 is k = 0 forwards; backwards it is the one before.
    signs = [1 - 2 * (e % 2) if readout == "bipolar" else 1 for e in range(len(tes))]
    late = [w.to_echo if s > 0 else w.to_echo - dwell for s in signs]
    end = w.read_post if signs[-1] > 0 else -w.read_pre
    most = max(abs(w.kz(k, nz)) for k in range(nz))
    needs = w.lasting(PREPHASE_US, w.read_pre, w.ky_most, most + w.half)
    back = w.lasting(PREPHASE_US, w.read_post - end, w.ky_most, most)
    for i in range(skip + nz * ny):
        start, phase = w.time, rf_spoil_deg * i * (i + 1) / 2
        k, j = divmod(i - skip, ny) if i >= skip else (nz // 2, w.centre)
        ky, kz = w.ky(w.rows[j]), w.kz(k, nz)
        w.pulse(flip, phase, "e")
        for e, (te, sign) in enumerate(zip(tes, signs, strict=True)):
            begin = start + w.after_pulse + te - late[e]
            free = int(begin - w.time) // 10 * 10
            if e == 0:
                w.move(min(free, needs), "te_ms", x=-w.read_pre, y=ky, z=kz - w.half)
            elif readout == "flyback":
                w.move(free, "te_ms", x=-w.read_total)
            w.wait(int(begin - w.time) // 10 * 10, "te_ms")
            if i >= skip:
                w.mark(ECO=e)
            w.read(sign=sign, phase_deg=phase, sampled=i >= skip)
        # Every file ends a repetition at the same place, whatever the direction of the last echo.
        w.move(back, "tr_ms", x=w.read_post - end, y=-ky, z=-kz)
        w.spoiler(nz, 1500)
        until(w, start, tr, "tr_ms")
