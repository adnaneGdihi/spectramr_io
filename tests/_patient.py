"""Helpers of the patient twin tests: one grid per anatomy, a closed-form spin-echo signal and
label neighbourhoods."""

from __future__ import annotations

import numpy as np
from spectramr_io import patient_twin as pt

GRIDS = {
    "brain": {"matrix": 128, "fov_mm": 224},
    "knee": {"matrix": 128, "fov_mm": 84},
    "heart": {"matrix": 128, "fov_mm": 380},
    "abdomen": {"matrix": 128, "fov_mm": 400},
    "prostate": {"matrix": 128, "fov_mm": 400},
    "breast": {"matrix": 128, "fov_mm": 360},
    "lumbar_spine": {"matrix": 208, "fov_mm": 300},
    "neck": {"matrix": 128, "fov_mm": 200},
    "shoulder": {"matrix": 128, "fov_mm": 180},
    "fetus": {"matrix": 128, "fov_mm": 420},
    "female_pelvis": {"matrix": 144, "fov_mm": 420},
    "thorax": {"matrix": 128, "fov_mm": 420},
    "hip": {"matrix": 512, "fov_mm": 400},
}


def render(spec, **kw):
    args = {**GRIDS[spec.anatomy], "field_t": 3.0, **kw}
    return pt.render_patient(spec, **args)


def healthy(spec, **kw):
    return render(pt.PatientSpec(spec.anatomy, "healthy", spec.seed), **kw)


def label(maps, name):
    return maps.labels.numpy() == maps.label_names.index(name)


def coords(maps):
    """The ``(y, x)`` mm of every object cell."""
    out = []
    for n, fov in zip(maps.labels.shape, maps.fov_mm, strict=True):
        pixel = fov / (n / maps.oversample)
        step = pixel / maps.oversample
        out.append((np.arange(n) + 0.5) * step - (n / maps.oversample // 2 + 0.5) * pixel)
    return np.meshgrid(*out, indexing="ij")


def spin_echo(maps, b, tr=4000.0, te=90.0):
    """Closed-form spin-echo signal with diffusion weighting ``b`` (s/mm^2), 90-180 degrees."""
    t1, t2, pd, adc = (
        m.numpy().astype(np.float64) for m in (maps.t1_ms, maps.t2_ms, maps.pd, maps.adc)
    )
    recovery = 1 - 2 * np.exp(-(tr - te / 2) / t1) + np.exp(-tr / t1)
    return pd * recovery * np.exp(-te / t2) * np.exp(-b * adc)
