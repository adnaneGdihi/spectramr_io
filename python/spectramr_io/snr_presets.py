"""``snr0`` of a few kinds of scanner, in place of the default that was taken from nothing.

``ScannerCondition.snr0`` is the SNR of unit signal for 1 mm^3 and 1 s of sampling at ``snr0_field_t``. The default, 12 at 3 T, is
an assumption, and carried down to low field it was 6 to 16 times too low in three open sets of real scans. The coils of
those differ, so no law of the field follows from them: each value stands for its scanner alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = ["SNR_PRESETS", "SnrPreset", "snr_preset"]


@dataclass(frozen=True)
class SnrPreset:
    """``snr0`` at ``field_t`` with its status, and what it stands on in ``note``."""

    snr0: float
    field_t: float
    status: str
    note: str


#: Status ``derived``: fitted with this simulator to one kind of scan of one scanner each, with one factor for all it leaves out.
SNR_PRESETS: Mapping[str, SnrPreset] = MappingProxyType(
    {
        "default": SnrPreset(12.0, 3.0, "assumption", "the default of ScannerCondition"),
        "halbach_47mt_phantom": SnrPreset(
            0.18, 0.047, "derived", "Halbach magnet, one coil, phantom: 3-D echo train of liquids whose T1 and T2 were fitted"
        ),
        "halbach_47mt_head": SnrPreset(
            0.50, 0.047, "derived", "Halbach magnet, one head coil: T1-weighted 3-D fast spin echo, literature relaxation times"
        ),
        "permanent_0t3_head": SnrPreset(
            4.4, 0.3, "derived", "best of 4 head coils, from repeats of a T1-weighted scan; the T2-weighted one agrees to 13 %"
        ),
        "clinical_3t_phantom": SnrPreset(
            32.8, 3.0, "derived", "combined image of a phantom, spin echo; the coil is not stated in the files"
        ),
    }
)  # fmt: skip


def snr_preset(name: str) -> dict[str, float]:
    """The arguments of ``ScannerCondition`` for ``name`` of :data:`SNR_PRESETS`: ``ScannerCondition(0.047, 1, coil_seed=0,
    **snr_preset("halbach_47mt_head"))``."""
    if name not in SNR_PRESETS:
        raise ValueError(f"unknown preset {name!r}; known: {sorted(SNR_PRESETS)}")
    row = SNR_PRESETS[name]
    return {"snr0": row.snr0, "snr0_field_t": row.field_t}
