"""The signal per unit density of one contrast, from a protocol, and the check that keeps a
frozen-contrast object from being scanned with another.

Four families, all magnitude at the echo: ``spin_echo`` and ``gradient_echo`` are the steady state
of :mod:`scanner_sequence` with the transverse magnetisation spoiled; ``inversion_recovery`` is an
inverted spin echo with an ideal 180 degree inversion and refocusing in its recovery;
``fast_spin_echo`` is the echo at the effective TE of the extended phase graph of
:mod:`scanner_closed_echo`, after an ideal inversion if ``ti_ms`` is given. Float64, on the maps'
device.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from spectramr_io import _native
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_closed_echo import steady_train
from spectramr_io.scanner_sequence import read_cartesian, steady_mz

__all__ = [
    "Contrast",
    "as_contrast",
    "contrast_of",
    "fingerprint",
    "freeze_record",
    "require_contrast",
    "signal",
]

#: The key of ``TissueMaps.record`` that marks a frozen contrast.
FROZEN = "frozen_contrast"
_FAMILIES: dict[str, Callable[..., Any]] = {}


def _family(mz: Callable[..., Any]) -> Callable[..., Any]:
    _FAMILIES[mz.__name__.lstrip("_")] = mz
    return mz


@_family
def _spin_echo(c: Contrast, t1_s: Any, angle: Any, turn: Any) -> Any:
    a = {"spin_echo": True, "tau": c.te_ms * 5e-4, "tr": c.tr_ms * 1e-3}
    return steady_mz(a, t1_s, angle, turn)[0]


@_family
def _gradient_echo(c: Contrast, t1_s: Any, angle: Any, turn: Any) -> Any:
    return steady_mz({"spin_echo": False, "tr": c.tr_ms * 1e-3}, t1_s, angle, turn)[0]


@_family
def _inversion_recovery(c: Contrast, t1_s: Any, angle: Any, turn: Any) -> Any:
    import torch

    ti, tr, half = c.ti_ms * 1e-3, c.tr_ms * 1e-3, c.te_ms * 5e-4
    return (
        1.0
        - 2.0 * torch.exp(-ti / t1_s)
        + 2.0 * torch.exp(-(tr - half) / t1_s)
        - torch.exp(-tr / t1_s)
    )


def _fast_spin_echo(c: Contrast, t1_ms: Any, t2_ms: Any) -> Any:
    import torch

    t1, t2 = (v.double().flatten() * 1e-3 for v in torch.broadcast_tensors(t1_ms, t2_ms))
    a = {
        "flip": c.flip_deg, "refocus": [c.refocus_deg] * c.echoes, "esp": c.esp_ms * 1e-3,
        "tr": c.tr_ms * 1e-3, "inversion": None if c.ti_ms is None else 180.0,
        "ti": 0.0 if c.ti_ms is None else c.ti_ms * 1e-3, "restore": 90.0 if c.restore else None,
    }  # fmt: skip
    echoes = steady_train(a, t1, t2, torch.ones_like(t1))[0]
    return echoes[c.echo - 1].abs().reshape(torch.broadcast_shapes(t1_ms.shape, t2_ms.shape))


@dataclass(frozen=True)
class Contrast:
    """One protocol: times in ms, ``flip_deg`` the excitation, ``b_value`` in s/mm^2. A
    ``fast_spin_echo`` needs ``etl`` and ``esp_ms``; its ``te_ms`` is the effective TE, and ``restore`` turns the
    echo after the last one back to z, as the option of ``sequence_library`` does."""

    family: str
    tr_ms: float
    te_ms: float
    flip_deg: float = 90.0
    refocus_deg: float = 180.0
    ti_ms: float | None = None
    b_value: float = 0.0
    etl: int | None = None
    esp_ms: float | None = None
    restore: bool = False

    @property
    def echoes(self) -> int:
        """The echoes of the train with the one that ``restore`` turns back, which is not read."""
        return int(self.etl or 0) + self.restore

    @property
    def echo(self) -> int:
        """The echo of a train nearest the effective TE, from 1."""
        return math.floor(self.te_ms / self.esp_ms + 0.5)

    def __post_init__(self) -> None:
        known = sorted([*_FAMILIES, "fast_spin_echo"])
        if self.family not in known:
            raise ValueError(f"unknown contrast family {self.family!r}; known: {known}")
        times = (self.tr_ms, self.te_ms)
        if not all(math.isfinite(v) and v > 0 for v in times) or self.te_ms >= self.tr_ms:
            raise ValueError(f"contrast: need 0 < te_ms < tr_ms, got {self.te_ms}, {self.tr_ms}")
        train = self.family == "fast_spin_echo"
        if not train and (self.ti_ms is None) == (self.family == "inversion_recovery"):
            raise ValueError(f"contrast: ti_ms belongs to inversion_recovery, got {self.family}")
        if self.ti_ms is not None and not 0 < self.ti_ms < self.tr_ms - self.te_ms:
            raise ValueError(f"contrast: need 0 < ti_ms < tr_ms - te_ms, got {self.ti_ms}")
        if (self.etl is None) == train or (self.esp_ms is None) == train:
            raise ValueError(
                f"contrast: etl and esp_ms belong to fast_spin_echo, got {self.family}"
            )
        if not isinstance(self.restore, bool) or (self.restore and not train):
            raise ValueError(f"contrast: restore is a bool of fast_spin_echo, got {self.restore!r}")
        if train:
            span = (self.ti_ms or 0.0) + self.echoes * (self.esp_ms or 0.0)
            if not (self.esp_ms > 0 and 1 <= self.echo <= self.etl and span < self.tr_ms):
                raise ValueError(
                    f"contrast: te_ms {self.te_ms} must be an echo of the train of {self.etl} "
                    f"spaced {self.esp_ms} ms, which must end within tr_ms"
                )
        if not (0 < self.flip_deg < 360 and 0 < self.refocus_deg < 360 and self.b_value >= 0):
            raise ValueError("contrast: flip_deg, refocus_deg in (0, 360) and b_value >= 0")


def signal(contrast: Contrast, t1_ms: Any, t2_ms: Any, adc: Any = None) -> Any:
    """``|M_xy|`` at the echo per unit density, float64 of the shape of ``t1_ms``. ``adc`` in
    mm^2/s is needed when ``b_value > 0``."""
    import torch

    if contrast.family == "fast_spin_echo":
        s = _fast_spin_echo(contrast, t1_ms, t2_ms)
    else:
        t1_s = t1_ms.double() * 1e-3
        angle = t1_s.new_full((), math.radians(contrast.flip_deg))
        echo = contrast.family != "gradient_echo"
        turn = t1_s.new_full((), math.cos(math.radians(contrast.refocus_deg))) if echo else None
        s = _FAMILIES[contrast.family](contrast, t1_s, angle, turn) * torch.sin(angle)
        if echo:
            s = s * 0.5 * (1.0 - turn)
        s = s.abs() * torch.exp(-contrast.te_ms / t2_ms.double())
    if contrast.b_value > 0:
        if adc is None:
            raise ValueError(f"contrast: b = {contrast.b_value} s/mm^2 needs an ADC map")
        s = s * torch.exp(-contrast.b_value * adc.double())
    return s


def contrast_of(seq: PulseqSequence, field_t: float, voxel_mm: float = 5.0) -> Contrast:
    """The contrast of a sequence the closed form reads; raises for any other (inversion, echo
    train, echo planar, balanced)."""
    a = read_cartesian(seq, field_t, voxel_mm)
    te_ms = float(a["t"][len(a["t"]) // 2]) * 1e3
    # Written to 1 us, so that the raster's rounding does not tell two equal protocols apart.
    return Contrast(
        family="spin_echo" if a["spin_echo"] else "gradient_echo",
        tr_ms=round(a["tr"] * 1e3, 3),
        te_ms=round(te_ms, 3),
        flip_deg=float(a["flip"]),
        refocus_deg=float(a["refocus"]),
        b_value=float(a["b"]),  # not rounded: a plain readout's own b is in its replay
    )


def as_contrast(value: Any, field_t: float, voxel_mm: float) -> Contrast:
    if isinstance(value, Contrast):
        return value
    if isinstance(value, PulseqSequence):
        return contrast_of(value, field_t, voxel_mm)
    raise TypeError(f"a contrast is a Contrast or a PulseqSequence, got {type(value).__name__}")


def fingerprint(seq: PulseqSequence, field_t: float) -> str:
    """A digest of the pulses and the periods between them."""
    periods, readouts = _native.sequence_periods(seq.native, float(field_t))
    h = hashlib.sha256()
    for p in periods:
        row = (p["flip_deg"], p["phase_rad"], p["dt_s"], *p["q"])
        h.update(",".join(f"{v:.6g}" for v in row).encode() + b";")
    h.update(",".join(str(r["period"]) for r in readouts).encode())
    return h.hexdigest()[:16]


def freeze_record(contrast: Contrast, original: PulseqSequence | None, field_t: float) -> dict:
    return {
        "contrast": asdict(contrast),
        "fingerprint": None if original is None else fingerprint(original, field_t),
    }


def require_contrast(maps: Any, seq: PulseqSequence) -> None:
    """Raise unless ``seq`` may scan ``maps``: maps of a frozen contrast take their own only."""
    # ``scan`` takes any object with the maps' fields, which need not have a record.
    frozen = getattr(maps, "record", {}).get(FROZEN)
    if frozen is None:
        return
    want = Contrast(**frozen["contrast"])
    if frozen["fingerprint"] == fingerprint(seq, maps.field_t):
        return
    try:
        got = contrast_of(seq, maps.field_t, float(maps.slice_mm))
    except ValueError as err:
        raise ValueError(
            f"frozen contrast: these maps hold the image of {want} and cannot tell that this "
            f"sequence has it ({err}); build them with original=<its .seq> or with "
            "other_sequences='frozen'"
        ) from None
    same = got.family == want.family and all(
        math.isclose(getattr(got, n), getattr(want, n), abs_tol=tol)
        for n, tol in (("tr_ms", 0.1), ("te_ms", 0.1), ("flip_deg", 0.1),
                       ("refocus_deg", 0.1), ("b_value", 2.0))
    )  # fmt: skip
    if not same:
        raise ValueError(
            f"frozen contrast: these maps hold the image of {want}, the sequence is {got}; "
            "their contrast does not change with the sequence (other_sequences='frozen' to scan "
            "them all the same)"
        )
