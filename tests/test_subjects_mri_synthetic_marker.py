"""``SyntheticMarkerTransform`` from ``sio``."""

from __future__ import annotations

import pytest
from _mri_physics import (
    GPU,
    alone_and_in_compose,
    assert_device_matches,
    drawn,
    loaded,
    rand,
    sio,
    subject,
    torch,
)


def _subject(**entries):
    return subject(input=rand(2, 32, 24, 2), **entries)


def test_the_marker_follows_the_seed_and_the_sample():
    stage = sio.SyntheticMarkerTransform(amplitude=0.5, run_seed=7)
    out = alone_and_in_compose(stage, _subject)
    marker, x = out["marker"].data, _subject()["input"].data
    assert torch.equal(out["input"].data, x) and marker.shape == x.shape
    assert 0 < float(marker.max()) <= 0.5 * float(x.abs().max())
    assert not torch.equal(marker, drawn(stage, _subject(slice_index=3))["marker"].data)
    fixed = sio.SyntheticMarkerTransform(seed=1)
    assert torch.equal(
        drawn(fixed, _subject())["marker"].data,
        drawn(fixed, _subject(slice_index=3))["marker"].data,
    )


@pytest.mark.xfail(strict=True, reason="the host loader drops an entry a Rust stage adds")
def test_the_loader_serves_the_marker():
    assert "marker" in loaded(sio.SyntheticMarkerTransform(run_seed=7), _subject)


def test_no_seed_is_refused():
    with pytest.raises(ValueError, match="`run_seed` is None"):
        drawn(sio.SyntheticMarkerTransform(), _subject())


@GPU
def test_cuda():
    stage = sio.SyntheticMarkerTransform(run_seed=7)
    assert_device_matches(stage, _subject, 1e-5, ("input", "marker"))
