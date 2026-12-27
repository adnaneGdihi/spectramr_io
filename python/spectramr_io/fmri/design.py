"""The design matrix of a first-level model: task regressors, cosine drift and confounds."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.functional_paradigm import HRF, Events, hrf_kernel, task_response

__all__ = ["Design", "design_matrix"]


@dataclass(frozen=True)
class Design:
    """``matrix (T, P)`` and the name of each of its columns."""

    matrix: np.ndarray
    names: tuple[str, ...]


def _cosines(n: int, order: int) -> np.ndarray:
    """``(n, order)``: the cosines of 1 to ``order`` half periods over the run (DCT-II)."""
    at = (np.arange(n) + 0.5) / n
    return np.cos(math.pi * at[:, None] * np.arange(1, order + 1))


def design_matrix(
    conditions: Mapping[str, Events],
    frame_times_s: Any,
    *,
    hrf: HRF | None = None,
    high_pass_s: float | None = 128.0,
    confounds: Any = None,
    confound_names: tuple[str, ...] | None = None,
) -> Design:
    """One regressor per condition (its events convolved with ``hrf``, the response of the
    functional twin), the confounds ``(T, K)``, cosines of periods of at least ``high_pass_s``
    (``None``: none) and a constant, at ``frame_times_s``.

    ``frame_times_s`` is the time of each volume on the clock of the events: its start plus the
    reference time of the slice timing correction. Volumes must be evenly spaced.
    """
    times = np.asarray(frame_times_s, dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all():
        raise ValueError("frame_times_s must be a finite 1-D array of at least two times")
    steps = np.diff(times)
    tr = float(steps.mean())
    if not (tr > 0 and np.allclose(steps, tr, rtol=1e-6, atol=1e-9)):
        raise ValueError("frame_times_s must increase in even steps")
    n = times.size
    kernel = hrf_kernel(HRF() if hrf is None else hrf)
    columns = [task_response(e, kernel, times)[:, None] for e in conditions.values()]
    names = [str(k) for k in conditions]
    if confounds is not None:
        extra = np.asarray(confounds, dtype=np.float64)
        extra = extra[:, None] if extra.ndim == 1 else extra
        if extra.ndim != 2 or len(extra) != n or not np.isfinite(extra).all():
            raise ValueError(f"confounds must be a finite ({n}, K) array")
        given = confound_names or tuple(f"confound{i}" for i in range(extra.shape[1]))
        if len(given) != extra.shape[1]:
            raise ValueError("confound_names and confounds differ in length")
        columns.append(extra - extra.mean(0))
        names += given
    elif confound_names is not None:
        raise ValueError("confound_names without confounds")
    if high_pass_s is not None:
        if not high_pass_s > 0:
            raise ValueError(f"high_pass_s must be positive, got {high_pass_s}")
        order = min(math.floor(2 * n * tr / high_pass_s), n - 1)
        columns.append(_cosines(n, order))
        names += [f"drift{k}" for k in range(1, order + 1)]
    columns.append(np.ones((n, 1)))
    names.append("constant")
    if len(set(names)) != len(names):
        raise ValueError(f"column names repeat: {names}")
    return Design(np.concatenate(columns, 1), tuple(names))
