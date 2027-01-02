"""The phase-encode axis of a ``(C, W, H, D)`` image, which its caller declares."""

from __future__ import annotations

__all__ = ["PE_AXES", "check_pe_axis"]

PE_AXES: tuple[str, ...] = ("W", "H")


def check_pe_axis(pe_axis: object) -> str:
    """``pe_axis`` if it is one of :data:`PE_AXES`; anything else raises."""
    if pe_axis not in PE_AXES:
        raise ValueError(f"pe_axis must be one of {list(PE_AXES)}, got {pe_axis!r}")
    return str(pe_axis)
