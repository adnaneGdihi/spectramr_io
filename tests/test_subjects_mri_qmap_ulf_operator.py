"""``SimulateULFFromQMaps`` from ``sio``."""

from __future__ import annotations

import pytest
from _mri_physics import (
    GPU,
    alone_and_in_compose,
    assert_device_matches,
    drawn,
    rand,
    sio,
    subject,
    torch,
)

ALL = {"enable_gnl": True, "enable_maxwell": True}


def _subject(**entries):
    maps = [rand(1, 16, 12, 1, seed=i).abs() for i in range(3)]
    return subject(pd=maps[0], t1=maps[1] * 800 + 300, t2=maps[2] * 60 + 20, **entries)


@pytest.mark.parametrize("options", [{}, ALL, {"enable_noise": False, "enable_emi": False}])
def test_both_fields_are_rendered(options):
    stage = sio.SimulateULFFromQMaps(3.0, run_seed=7, **options)
    out = alone_and_in_compose(stage, _subject)
    assert out["input"].data.shape[1:] == out["target"].data.shape[1:] == (16, 12, 1)
    other = drawn(stage, _subject(slice_index=3))
    for key in ("input", "target"):
        fixed = not options.get("enable_noise", True)
        assert torch.equal(other[key].data, out[key].data) is fixed


@pytest.mark.parametrize("options", [{"b0_source": 0.0}, {"b0_source": 3.0, "b0_target": -1.0}])
def test_a_field_is_refused(options):
    with pytest.raises(ValueError, match="must be > 0 Tesla"):
        sio.SimulateULFFromQMaps(**options)


def test_a_missing_map_is_refused():
    with pytest.raises(ValueError, match=r"missing \['t2star'\]"):
        drawn(sio.SimulateULFFromQMaps(3.0, t2_map="t2star", run_seed=7), _subject())


@GPU
@pytest.mark.parametrize("options", [{}, ALL])
def test_cuda(options):
    stage = sio.SimulateULFFromQMaps(3.0, run_seed=7, **options)
    assert_device_matches(stage, _subject, 1e-4, ("input", "target"))
