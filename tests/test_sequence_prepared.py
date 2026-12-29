"""MPRAGE and MP2RAGE: when their pulses fall, and the signal against the recursion of Mz. SIMULATED data."""

import math
from typing import Any

import numpy as np
import pytest
from _family_helpers import (
    FOV,
    GEOMETRY,
    T2,
    N,
    centre,
    e,
    scan,
    spoiled_shots,
    times_of,
    tissue,
    written,
)
from spectramr_io.sequence_encoding import (
    encode,
    played_images,
    played_kspace,
    volume_kspace,
)
from spectramr_io.sequence_library import write_sequence

TRAIN = {"te_ms": 4.0, "echo_spacing_ms": 9.0}
ONE: dict[str, Any] = {**TRAIN, "tr_ms": 1500.0, "ti_ms": 500.0, "flip_deg": 8.0}
TWO: dict[str, Any] = {**TRAIN, "tr_ms": 2500.0, "ti_ms": (400.0, 1300.0), "flip_deg": (5.0, 7.0)}
THICK: dict[str, Any] = {**GEOMETRY, **ONE, "slice_mm": 80.0, "partitions": 8, "dummies": 0}


def events(tis, flips, lines=N, before=N // 2, es=9.0):
    out = [(0.0, 180.0)]
    for ti, flip in zip(tis, flips, strict=True):
        out += [(ti + (i - before) * es, flip) for i in range(lines)]
    return out


def test_the_times_of_the_pulses_are_those_asked_for():
    pulses = times_of(written("mp2rage", dummies=1, **TWO))
    inversions = [t for t, use in pulses if use == "i"]
    assert np.diff(inversions) * 1e3 == pytest.approx(2500.0)
    after = np.array([t for t, use in pulses if use == "e" and t > inversions[1]]) - inversions[1]
    np.testing.assert_allclose(
        after * 1e3, [t for t, _ in events(*[TWO[k] for k in ("ti_ms", "flip_deg")])[1:]]
    )


def test_mprage_follows_the_recursion_of_mz():
    code, signal = scan("mprage", dummies=2, **ONE)
    mz = spoiled_shots(3, period=1500.0, events=events([500.0], [8.0]))[1 + N // 2]
    want = abs(mz) * math.sin(math.radians(8.0)) * e(4.0, T2)
    assert abs(centre(played_kspace(signal, code, (N, N), FOV)[0])) == pytest.approx(want, rel=0.02)


def test_mp2rage_gives_two_images_whose_ratio_depends_on_t1_and_not_on_the_density():
    ratios = []
    for t1, pd in ((700.0, 1.0), (700.0, 0.4), (1400.0, 1.0)):
        code, signal = scan("mp2rage", tissue(t1=t1, pd=pd), dummies=2, **TWO)
        images = played_images(signal, code, (N, N), FOV, "SET")
        assert sorted(images) == [0, 1] and all(sampled.all() for _, sampled in images.values())
        first, second = (centre(images[i][0]) for i in (0, 1))
        mz = spoiled_shots(3, period=2500.0, events=events(TWO["ti_ms"], TWO["flip_deg"]), t1=t1)
        for got, m, flip in ((first, mz[1 + N // 2], 5.0), (second, mz[1 + N + N // 2], 7.0)):
            want = pd * m * math.sin(math.radians(flip)) * e(4.0, T2)
            assert abs(got) == pytest.approx(abs(want), abs=2e-3)  # RF spoiling leaves a little
        ratios.append((first * second.conjugate()).real / (abs(first) ** 2 + abs(second) ** 2))
    assert ratios[0] == pytest.approx(ratios[1], abs=1e-4)
    assert abs(ratios[0] - ratios[2]) > 0.05


def test_the_train_of_a_volume_runs_through_the_partitions():
    code = encode(write_sequence("mprage", **THICK))
    k = np.round(code.k * np.array([0.224, 0.224, 0.08])).astype(int)[::N]
    assert np.array_equal(k[:, 2], np.tile(np.arange(-4, 4), N))
    assert np.array_equal(k[:, 1], np.repeat(np.arange(-N // 2, N // 2), 8))
    pulses = times_of(write_sequence("mprage", **THICK))
    assert (pulses[1 + 4][0] - pulses[0][0]) * 1e3 == pytest.approx(500.0)  # to partition 4 of 8
    import torch

    filled = volume_kspace(torch.ones(1, len(code.k)), code.k, (8, N, N))
    assert filled.shape == (1, 8, N, N)


@pytest.mark.parametrize(
    ("family", "options", "match"),
    [
        ("mprage", {**ONE, "ti_ms": 50.0}, "ti_ms"),
        ("mprage", {**ONE, "tr_ms": 510.0}, "tr_ms"),
        ("mprage", {**ONE, "echo_spacing_ms": 5.0}, "echo_spacing_ms"),
        ("mprage", {**ONE, "partitions": 7}, "partitions"),
        ("mprage", {**ONE, "dummies": -1}, "dummies"),
        ("mp2rage", {**TWO, "ti_ms": (400.0,)}, "two values"),
        ("mp2rage", {**TWO, "ti_ms": (400.0, 450.0)}, "ti_ms"),
    ],
)
def test_refusals(family, options, match):
    with pytest.raises(ValueError, match=match):
        written(family, **options)
