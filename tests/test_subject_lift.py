"""A Python subject's non-image entries: scalars and flat lists or tuples of them lift and
round-trip, a list or tuple that cannot lift raises by name, anything else stays on the Python
side and comes back untouched."""

from __future__ import annotations

import numpy as np
import pytest
import torch

nat = pytest.importorskip("spectramr_io")
T = pytest.importorskip("spectramr.data.plane")


def _stage():
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "SelectMiddleSlice"

        def _plane_options(self):
            return {"include": ["input"]}

    return Shell()


def _through(**entries):
    sub = T.Subject(input=T.ScalarImage(tensor=torch.zeros(1, 4, 3, 5)), file_id="f", **entries)
    return _stage()(sub)


@pytest.mark.parametrize("value", [[1, 0, 2], ["a", 2.5, True], (3, "b", 1.5), [], None])
def test_a_flat_list_or_tuple_round_trips(value) -> None:
    out = _through(extra=value)
    assert type(out["extra"]) is type(value) and out["extra"] == value


def test_a_list_reaches_the_stage() -> None:
    sub = T.Subject(_g=T.ScalarImage(tensor=torch.zeros(6, 4, 8, 6, dtype=torch.complex64)),
                    _g_order=[1, 0, 2], _g_context="c", _g_loo="stack", file_id="f0")  # fmt: skip
    from spectramr.data.plane.transform import NativeStage, Transform

    class Target(NativeStage, Transform):
        _plane_stage = "RepetitionTarget"

        def _plane_options(self):
            return {}

    opts = {"groups": ["_g"], "target_mode": "complex_mean", "public": "_g", "combine": None}
    out = nat.plane_stage_apply(Target(), sub, overrides=opts)  # raised on a dropped order
    assert "_g" in out


@pytest.mark.parametrize(("value", "kind"), [([[1, 2]], "list"), ((1, [2]), "tuple"),
                                             ([1, None], "list"), ([2**70], "list")])  # fmt: skip
def test_a_list_or_tuple_the_plane_cannot_lift_raises_naming_it(value, kind) -> None:
    with pytest.raises(TypeError, match=rf"'extra' is a {kind} the plane cannot lift"):
        _through(extra=value)


@pytest.mark.parametrize("value", [object(), {"a": 1}, np.zeros(3, np.float32), 2**70])
def test_any_other_entry_passes_through_untouched(value) -> None:
    assert _through(extra=value)["extra"] is value
