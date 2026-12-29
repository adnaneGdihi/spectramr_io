"""Fat with the lines of its spectrum instead of one. SIMULATED.

A cell of fat in ``TissueMaps`` has one chemical shift, that of the methylene line. :func:`fat_lines` splits it into the six lines of
:data:`FAT_LINES`, as layers of a ``Slab`` that ``scan`` adds; :func:`play_lines` adds the plays of the lines, for a ``play`` or a
``play_volume``. Lines do not interact, so both are exact for the model: uncoupled lines that share the T1 and T2 of the fat.
A fat pulse acts on each line at its own shift, so the olefinic line beside water outlasts it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.tissue_maps import FAT_LINE, Slab, TissueMaps, fat_cells, slab, whole_thickness

__all__ = ["FAT_LINES", "FatLine", "fat_lines", "line_parts", "play_lines"]

#: Resonance of water on the scale of the lines, ppm.
WATER_PPM = 4.7


@dataclass(frozen=True)
class FatLine:
    """A line at ``ppm`` (water at :data:`WATER_PPM`) with the ``share`` of the signal of fat."""

    name: str
    ppm: float
    share: float
    status: str


_LIVER = "Hamilton et al. 2011 (10.1002/nbm.1622)"
#: The spectrum of liver fat. The abstract of the source gives the lines, their shifts, the ratios to methylene (allylic 0.172,
#: methyl 0.125), 0.006 at 2.75 ppm and 0.086 beside water; the split of the last is recalled.
FAT_LINES = (
    FatLine("methylene", 1.3, 0.908 / 1.297, f"derived: {_LIVER}"),
    FatLine("methyl", 0.9, 0.908 * 0.125 / 1.297, f"derived: {_LIVER}"),
    FatLine("allylic", 2.1, 0.908 * 0.172 / 1.297, f"derived: {_LIVER}"),
    FatLine("diallylic", 2.75, 0.006, f"source: {_LIVER}"),
    FatLine("glycerol", 4.2, 0.039, "assumption"),
    FatLine("olefinic", 5.3, 0.047, "assumption"),
)


def _checked(lines: Sequence[FatLine]) -> tuple[FatLine, ...]:
    lines = tuple(lines)
    if not lines or not all(isinstance(v, FatLine) and v.share > 0 for v in lines):
        raise ValueError("fat lines: needs FatLine rows with a positive share")
    if abs(sum(v.share for v in lines) - 1.0) > 1e-6:
        raise ValueError("fat lines: the shares must add up to 1")
    if len({v.name for v in lines}) != len(lines):
        raise ValueError("fat lines: two lines have one name")
    return lines


def _split(maps: TissueMaps, lines: tuple[FatLine, ...]) -> list[TissueMaps]:
    """The water of ``maps`` with the first line, then each further line alone."""
    import torch

    if FAT_LINE in maps.record or "fat_lines" in maps.record:
        raise ValueError("fat lines: the fat of these maps is split already")
    fat = fat_cells(maps)
    note = {**maps.record, "simulated": "SIMULATED"}
    note["fat_lines"] = {v.name: [v.ppm, v.share, v.status] for v in lines}
    first = replace(maps, pd=torch.where(fat, maps.pd * lines[0].share, maps.pd), record=note)
    return [first] + [
        replace(
            maps, pd=torch.where(fat, maps.pd * v.share, 0.0),
            # The maps hold the shift of methylene, which a caller may have set.
            ppm=torch.where(fat, maps.ppm + (v.ppm - lines[0].ppm), maps.ppm),
            flow=None, record={**note, FAT_LINE: v.name},
        )
        for v in lines[1:]
    ]  # fmt: skip


def fat_lines(maps: TissueMaps, lines: Sequence[FatLine] = FAT_LINES) -> TissueMaps:
    """``maps``, one slice or a :class:`Slab`, with the fat of every layer split into ``lines``, as a Slab for ``scan``. The first of
    ``lines`` is the one that the maps hold. Apply it last: the other patient operations refuse the result. Maps without fat
    come back as they are."""
    lines = _checked(lines)
    if not isinstance(maps, TissueMaps):
        raise TypeError("fat_lines: needs TissueMaps or a Slab; map it over the slices of a volume")
    thick = isinstance(maps, Slab)
    if thick:
        whole_thickness(maps, "fat_lines")
    layers = maps.layers if thick else (maps,)
    parts: list[TissueMaps] = []
    for layer in layers:
        found = bool((fat_cells(layer) & (layer.pd > 0)).any())
        parts += _split(layer, lines) if found else [layer]
    if len(parts) == len(layers):
        return maps
    # A Slab adds the mean of its layers.
    gain = len(parts) / len(layers)
    note = {k: v for k, v in maps.record.items() if k != "volume"}
    note |= {"pools": "fat_lines", "simulated": "SIMULATED"}
    note["fat_lines"] = {v.name: [v.ppm, v.share, v.status] for v in lines}
    parts = [
        replace(p, pd=p.pd * gain, record={**note, **{k: p.record[k] for k in (FAT_LINE,) if k in p.record}})
        for p in parts
    ]  # fmt: skip
    out = slab(parts)
    return replace(out, labels=maps.labels, lesion=maps.lesion, record=note)


def line_parts(maps: Any, lines: Sequence[FatLine] = FAT_LINES) -> list[Any]:
    """The objects whose signals add up to that of ``maps`` (one slice, or the layers of a volume) with its fat in ``lines``:
    the water with the first line, then the fat alone, once per further line."""
    lines = _checked(lines)
    if isinstance(maps, Slab):
        raise ValueError("play_lines: a Slab is served by scan(fat_lines(maps))")
    if isinstance(maps, TissueMaps):
        return _split(maps, lines)
    return [list(part) for part in zip(*(_split(m, lines) for m in maps), strict=True)]


def play_lines(
    seq: Any, maps: Any, scanner: Any, *, noise_seed: int | None, lines: Sequence[FatLine] = FAT_LINES,
    run: Any = None, **play: Any,
) -> Any:  # fmt: skip
    """``run(seq, maps, scanner, noise_seed=..., **play)`` with the fat of ``maps`` in ``lines``. ``run`` is ``scanner_twin.play``
    (the default, one slice) or ``scanner_volume.play_volume`` (a sequence of layers). It costs a play per line; the noise and the
    converter come once. Returns what ``run`` returns."""
    from spectramr_io.scanner_twin import _convert
    from spectramr_io.scanner_twin import play as play_slice

    run = play_slice if run is None else run
    first, *others = line_parts(maps, lines)
    exact = replace(scanner, digitiser=None)
    out = run(seq, first, exact, noise_seed=noise_seed, **play)
    signal = out.signal
    for part in others:
        signal = signal + run(seq, part, exact, noise_seed=None, **play).signal
    return _convert(replace(out, signal=signal), scanner)
