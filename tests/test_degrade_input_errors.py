"""Inputs that used to panic or overflow in a degradation raise a named error instead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _degrade_inputs import with_voxel

native = pytest.importorskip("spectramr_native")
RECEIVE = np.load(Path(__file__).parent / "goldens" / "degrade_receive_golden.npz")
CASE = "physics_registry__emi_burst__default__complex__1.0"


def degrade(source, axis, x, theta=0.6, **kw):
    out = np.empty_like(x)
    native.degrade_into(source, axis, x, out, theta, 7, **with_voxel(axis, kw))
    return out


@pytest.mark.parametrize("start", [1.0, 1.5, -0.25, float("nan")])
def test_emi_burst_refuses_a_start_draw_outside_the_unit_interval(start):
    draws = {
        k.rsplit("__", 1)[1]: RECEIVE[k].copy()
        for k in RECEIVE.files
        if k.startswith(f"draw__{CASE}__")
    }
    x = RECEIVE["x__complex"]
    degrade("physics_registry", "emi_burst", x, 1.0, draws=draws)
    draws["start"][-1] = start
    with pytest.raises(ValueError, match="emi_burst: the start draw of sample 1"):
        degrade("physics_registry", "emi_burst", x, 1.0, draws=draws)


@pytest.mark.parametrize("n_tones", [2**62, 1e300])
def test_emi_refuses_a_tone_count_that_overflows_its_draws(n_tones):
    x = np.ones((1, 2, 8, 6), np.complex64)
    with pytest.raises(ValueError, match=r"emi: n_tones=.* overflows"):
        degrade("physics_registry", "emi", x, options={"n_tones": n_tones})


def test_emi_refuses_a_tone_table_it_cannot_allocate():
    x = np.ones((1, 2, 8, 6), np.complex64)
    with pytest.raises(ValueError, match="more than can be allocated"):
        degrade("physics_registry", "emi", x, options={"n_tones": 2.0**55})


def ported():
    return [(s, a) for s, a, st in native.degrade_table() if st.startswith("ported")]


@pytest.mark.parametrize("shape", [(0, 2, 8, 6), (1, 0, 8, 6), (1, 2, 0, 6), (1, 2, 8, 0)])
@pytest.mark.parametrize("dtype", [np.complex64, np.float32])
def test_every_ported_op_refuses_a_zero_dimension(shape, dtype):
    x = np.zeros(shape, dtype)
    for source, axis in ported():
        pool = "call" if axis in ("gaussian_noise", "rician_noise", "contrast") else None
        with pytest.raises(ValueError, match="zero dimension"):
            degrade(source, axis, x, pool=pool)
