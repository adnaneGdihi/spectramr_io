"""A small head and one sample per volume stage, for the tests of ``subjects/mri``."""

from __future__ import annotations

import numpy as np
import spectramr_io as sio
import torch

SIZE, SPACING = (32, 36, 30), 6.0


def affine(shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A RAS affine whose centre is ``shift`` mm from the origin."""
    out = np.diag([SPACING] * 3 + [1.0])
    out[:3, 3] = -SPACING * (np.array(SIZE) - 1) / 2 + np.array(shift)
    return out


def head(shift=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """``(X, Y, Z)``: a brain with two spots in a dark skull under a bright scalp."""
    axes = [(torch.arange(n) - (n - 1) / 2) * SPACING - s for n, s in zip(SIZE, shift, strict=True)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    r = ((x / 66) ** 2 + (y / 82) ** 2 + (z / 62) ** 2).sqrt()
    image = torch.full(SIZE, 0.02)
    image[r < 1.22] = 0.9
    image[r < 1.12] = 0.05
    image[r < 1] = 0.6
    for centre, size, value in (((20, 30, 10), 14, 0.35), ((-25, -20, 15), 18, 0.8)):
        d = ((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2).sqrt()
        image[d < size] = value
    return image


def write_template(path) -> str:
    """:func:`head` a little aside, as a NIfTI file."""
    sio.ScalarImage(tensor=head()[None], affine=affine((2.0, 2.0, 2.0))).save(str(path))
    return str(path)


#: Stage -> the options that act on :func:`subject`; ``TEMPLATE`` is a path the caller fills in.
TEMPLATE = "{template}"
OPTIONS = {
    "BrainExtraction": {"apply_to": ["target"], "iterations": 60},
    "CanonicalOrientation": {},
    "Deface": {},
    "DiffusionMotionCorrection": {"kind": "rigid", "target": "follow"},
    "GibbsUnringing": {"images": ["input", "target"]},
    "N4BiasFieldCorrection": {"images": ["input", "target"], "field_from": "target", "iterations": [5, 5]},
    "NormaliseToTemplate": {"template": TEMPLATE, "iterations": [2]},
    "RegisterToReference": {"kind": "translation"},
    "SeriesMotionCorrection": {"target": "follow"},
    "SliceTimingCorrection": {
        "times": [round(k / 15, 3) for k in range(SIZE[2])], "slice_axis": 2, "tr_s": 2.0,
        "target": "follow",
    },
    "SpatialSmoothing": {"fwhm_mm": 12.0, "images": ["input", "target"]},
    "SusceptibilityUnwarp": {},
}  # fmt: skip
SERIES = {"DiffusionMotionCorrection", "SeriesMotionCorrection", "SliceTimingCorrection"}


def stage(name: str, template: str = "", /, **changed):
    """``sio.<name>`` with the options of :data:`OPTIONS`."""
    options = {**OPTIONS[name], **changed}
    if options.get("template") == TEMPLATE:
        options["template"] = template
    return getattr(sio, name)(**options)


def subject(name: str = "", n: int = 0) -> sio.Subject:
    """Sample ``n`` for stage ``name``; no two samples are alike."""
    one = torch.roll(head(), n, 1)
    frames = 3 if name in SERIES else 1
    series = torch.stack([torch.roll(one, k % 2, 0) * (1 + 0.1 * k) for k in range(frames)])
    at = affine()
    if name == "CanonicalOrientation":
        at = at @ np.array([[-1.0, 0, 0, SIZE[0] - 1], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    entries: dict = {"file_id": f"f{n}"}
    if name == "SusceptibilityUnwarp":
        entries["phase_encode_axis"] = torch.tensor(-2)
    if name == "DiffusionMotionCorrection":
        entries["b_values"] = torch.tensor([0.0, 1000, 1000])
        entries["b_vectors"] = torch.tensor([[0.0, 0, 0], [0, 0.6, 0.8], [1, 0, 0]])
    return sio.Subject(
        input=sio.ScalarImage(tensor=series, affine=at),
        target=sio.ScalarImage(tensor=2 * torch.roll(series, 1, 2), affine=at),
        **entries,
    )


def linked(**more) -> sio.Subject:
    """A pair whose input has three names over one buffer, as a loader serves it."""
    x = 0.5 * head()[None] + 0.05
    names = {k: sio.ScalarImage(tensor=x, affine=affine()) for k in ("image", "kspace", "input")}
    target = sio.ScalarImage(tensor=head()[None] + 0.05, affine=affine())
    return sio.Subject(**names, target=target, **more)
