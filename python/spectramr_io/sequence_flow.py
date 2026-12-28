r"""The ``phase_contrast`` family: ``gradient_echo`` with a velocity-encoding gradient pair.

One file is one encoding. A pair of lobes of opposite area after the excitation changes the first
moment ``M1 = int g t dt`` of an axis and no other moment. A spin of velocity ``v`` gathers
``-2 pi v M1`` (``flow_moments.echo_moments``), so two files whose moments differ by ``-1 / (2 venc)``
differ in phase by ``pi v / venc``:

* ``venc_reference="compensated"``: the lobes of ``venc_state="reference"`` null ``M1`` of all three
  axes at the echo of the central line (of a line off the centre, ``y`` keeps the moment of its
  phase encoding); ``"encoded"`` does the same and adds ``-1 / (2 venc)`` on ``venc_axis``.
* ``venc_reference="opposite"``: ``+1 / (4 venc)`` (reference) and ``-1 / (4 venc)`` (encoded) are
  added on ``venc_axis``; nothing is compensated.

``partitions`` makes it the 3-D acquisition of ``gradient_echo``; the central line is then that of the
central partition, and off it ``z`` keeps the moment of the partition encoding.

The moments are those of the played gradients, and the lobes are the shortest that every encoding
of the same settings fits in, so all files share their timing.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from spectramr_io._kept import Kept, frozen
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_blocks import Geometry, Writer
from spectramr_io.sequence_cartesian import gradient_echo
from spectramr_io.sequence_options import RASTER, up
from spectramr_io.sequence_registry import family

__all__: list[str] = []

_AXES = "xyz"
#: Of the lobe times that one search tries, some ten.
_TRIALS = Kept(64)


def _trial(g: Geometry, lobe_us: int, timing: dict) -> np.ndarray:
    """``M1`` (cycles s / m) at the central echo with the lobes' time left empty, one for all
    encodings."""
    key = frozen(list(vars(g).values())), lobe_us, frozen(sorted(timing.items()))
    return _TRIALS.of(None, key, lambda: _played(g, lobe_us, timing))


def _played(g: Geometry, lobe_us: int, timing: dict) -> np.ndarray:
    from spectramr_io.flow_moments import echo_moments

    w = Writer(replace(g, matrix=(2, g.matrix[1]), partial_fourier=1.0, acceleration=1, acs_lines=0))
    w.after_excitation = lambda: w.wait(2 * lobe_us, "venc_cm_s")
    # Of two lines, and of two partitions, the second is the centre.
    gradient_echo(w, dummies=0, **timing)
    return echo_moments(read_pulseq(w.text("trial").encode()), 3.0)[0][-1]


def _added(moment: np.ndarray, venc: float, axis: int, reference: str) -> dict[str, np.ndarray]:
    """The moment each state's lobes add, ``venc`` in m/s."""
    one = np.zeros(3)
    one[axis] = 1.0
    if reference == "opposite":
        return {"reference": one / (4 * venc), "encoded": -one / (4 * venc)}
    return {"reference": -moment, "encoded": -moment - one / (2 * venc)}


def _lobes(g: Geometry, venc: float, axis: int, state: str, reference: str, timing: dict) -> tuple:
    """``(time of one lobe in us, areas of the first lobe in cycles/m)``."""
    probe = Writer(g)

    def plan(us: int) -> np.ndarray | None:
        moment = _trial(g, us, timing)
        # Every encoding must fit, so that all files have one timing: the largest of any axis.
        worst = max(
            np.abs(v).max() for a in range(3) for v in _added(moment, venc, a, reference).values()
        )
        area = worst / (us * 1e-6)
        if abs(probe._trapezoid(us, area)[1]) > probe.grad:
            return None
        # M1 of lobes of area A and -A, `us` apart, is -A * us.
        return -_added(moment, venc, axis, reference)[state] / (us * 1e-6)

    low, high, us = 0, None, 100
    while True:
        try:
            areas = plan(us)
        except ValueError as err:
            if "te_ms" not in str(err):  # such as a tr_ms too short, whatever the lobes
                raise
            high = us  # the lobes this long do not fit into te_ms
        else:
            if areas is not None:
                break
            low = us
        us = up(us * 1.5) if high is None else up((low + high) / 2)
        if high is not None and us >= high:
            raise ValueError("venc_cm_s: no lobe time fits both the gradients and te_ms")
    while us - low > RASTER:
        mid = up((low + us) / 2)
        mid = mid if mid < us else us - RASTER
        if (at := plan(mid)) is None:
            low = mid
        else:
            us, areas = mid, at
    return us, areas


@family(lines=True)
def _phase_contrast(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, venc_cm_s: float,
    venc_axis: str = "z", venc_state: str = "encoded", venc_reference: str = "compensated",
    dummies: int | None = None, rf_spoil_deg: float = 117.0, partitions: int | None = None,
) -> None:  # fmt: skip
    """A spoiled gradient echo of a slice or, with ``partitions``, a slab with velocity encoding
    (``sequence_flow``)."""
    if not (math.isfinite(venc_cm_s) and venc_cm_s > 0):
        raise ValueError(f"venc_cm_s must be positive, got {venc_cm_s}")
    for name, value, known in (
        ("venc_axis", venc_axis, tuple(_AXES)),
        ("venc_state", venc_state, ("reference", "encoded")),
        ("venc_reference", venc_reference, ("compensated", "opposite")),
    ):
        if value not in known:
            raise ValueError(f"unknown {name} {value!r}; known: {list(known)}")
    timing = {"tr_ms": tr_ms, "te_ms": te_ms, "flip_deg": flip_deg, "rf_spoil_deg": rf_spoil_deg}
    # The moment of the central echo does not depend on how many partitions there are.
    trial = timing if partitions is None else {**timing, "partitions": 2}
    try:
        us, areas = _lobes(
            w.g, venc_cm_s * 1e-2, _AXES.index(venc_axis), venc_state, venc_reference, trial
        )
    except ValueError as err:
        if "te_ms" not in str(err) and "venc_cm_s" not in str(err):
            raise
        raise ValueError(
            f"venc_cm_s {venc_cm_s:g} is not reachable within te_ms {te_ms:g} and "
            f"{w.g.max_grad_mt_m:g} mT/m, {w.g.max_slew_t_m_s:g} T/m/s: raise venc_cm_s or te_ms"
        ) from err

    def lobes() -> None:
        for sign in (1.0, -1.0):
            x, y, z = (sign * areas).tolist()
            w.move(us, "venc_cm_s", x=x, y=y, z=z)

    w.after_excitation = lobes
    gradient_echo(w, dummies=dummies, partitions=partitions, **timing)
