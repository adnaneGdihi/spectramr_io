"""The echo-planar families: ``echo_planar`` (a gradient echo), ``spin_echo_planar`` (with a refocusing pulse at
half the echo time) and ``multislice_echo_planar`` (either, of several slices and several of them at a time).

``acceleration`` widens the steps between lines and ``partial_fourier`` leaves out the first ones, so both
shorten the train. ``acs_lines`` are refused: steps of two sizes would distort the image in two ways. Read the
calibration from a file without ``acceleration``."""

from __future__ import annotations

from spectramr_io.sequence_blocks import Writer, dummy_count, flip_angle, until
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_parts import band_pulses
from spectramr_io.sequence_planar import echo_time, gradient_planar, refocused_planar, repeated
from spectramr_io.sequence_slices import groups_of, partition_moments

__all__: list[str] = []


@_family(lines=True)
def _echo_planar(
    w: Writer, *, te_ms: float, tr_ms: float | None = None, flip_deg: float = 90.0,
    dummies: int | None = None,
) -> None:  # fmt: skip
    """All lines after one excitation, read in alternating directions, a gradient echo at
    ``te_ms``. Without ``tr_ms`` the only excitation starts from equilibrium."""
    te, flip = echo_time(te_ms, refocused=False), flip_angle("flip_deg", flip_deg, 90.0)
    repeated(w, tr_ms, dummies, lambda on: gradient_planar(w, te, flip, sampled=on))


@_family(lines=True)
def _spin_echo_planar(
    w: Writer, *, te_ms: float, tr_ms: float | None = None, flip_deg: float = 90.0,
    dummies: int | None = None,
) -> None:  # fmt: skip
    """All lines after one excitation and one 180, in alternating directions: the centre of k-space is read at the spin
    echo, ``te_ms``. Without ``tr_ms`` the only excitation starts from equilibrium."""
    te, flip = echo_time(te_ms, refocused=True), flip_angle("flip_deg", flip_deg, 90.0)
    repeated(w, tr_ms, dummies, lambda on: refocused_planar(w, te, flip, sampled=on))


@_family(lines=True)
def _multislice_echo_planar(
    w: Writer, *, tr_ms: float, te_ms: float, slices: int, gap_mm: float = 0.0,
    slice_order: str = "interleaved", bands: int = 1, caipi_shift: int = 1, refocused: bool = False,
    flip_deg: float = 90.0, dummies: int | None = None,
) -> None:  # fmt: skip
    """One train of every slice in each repetition, ``bands`` slices to an excitation. ``caipi_shift`` steps kz
    with the rows (blipped CAIPI): the image of a slice moves by ``1 / caipi_shift`` of the reduced field of
    view from that of the one below it in its group, and the lowest stays in place. The label ``SLC`` is the group (``slices_of_readout``)."""
    if not isinstance(refocused, bool):
        raise ValueError(f"refocused must be a bool, got {refocused!r}")
    te, flip = echo_time(te_ms, refocused=refocused), flip_angle("flip_deg", flip_deg, 90.0)
    each, places, gap = groups_of(w, tr_ms, slices, slice_order, gap_mm, bands)
    band_pulses(w, bands, gap, "er" if refocused else "e")
    kz = partition_moments(w, bands, caipi_shift, gap)
    train = refocused_planar if refocused else gradient_planar
    skip = dummy_count(dummies, tr_ms)
    for i in range(-skip, 1):
        for group, z in places:
            start = w.time
            if i == 0:
                w.mark(SLC=group)
            train(
                w, te, flip, sampled=i == 0, kz=kz, offset_mm=z, still_mm=z - (bands - 1) / 2 * gap
            )
            w.spoiler(5)
            until(w, start, each, "tr_ms")
