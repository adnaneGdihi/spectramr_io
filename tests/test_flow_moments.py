"""What ``flow_moments`` keeps of a sequence between the scans of a protocol."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from spectramr_io import _native, flow_moments
from spectramr_io.sequence_library import parsed_sequence


def sequence(family, **kw):
    return parsed_sequence(family, matrix=(4, 8), fov_mm=(64.0, 128.0), slice_mm=6.0, **kw)


def test_whether_a_sequence_is_balanced_is_read_once_for_every_voxel(monkeypatch):
    spoiled = sequence("gradient_echo", tr_ms=20.0, te_ms=5.0, flip_deg=10.0, dummies=3)
    balanced = sequence("balanced_ssfp", tr_ms=8.0, flip_deg=30.0)
    read, reads = _native.sequence_periods, []

    def counted(*args):
        reads.append(args)
        return read(*args)

    monkeypatch.setattr(flow_moments._native, "sequence_periods", counted)
    for _ in range(3):
        assert not flow_moments._balanced(spoiled, 3.0, 6.0)
        assert flow_moments._balanced(balanced, 3.0, 6.0)
    assert len(reads) == 2
    # The same moment turns less than half a cycle across a thin enough voxel.
    assert flow_moments._balanced(spoiled, 3.0, 1e-3)
    assert len(reads) == 2
    periods, _ = read(spoiled.native, 3.0)
    net = max(np.linalg.norm(p["q"]) for p in periods[1:-1])
    edge = 500.0 / net
    assert flow_moments._balanced(spoiled, 3.0, edge * 0.999)
    assert not flow_moments._balanced(spoiled, 3.0, edge * 1.001)
