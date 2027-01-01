"""A Python subject's non-image entries: scalars and flat lists or tuples of them lift and
round-trip, a list or tuple that cannot lift raises by name, anything else stays on the Python
side and comes back untouched."""

from __future__ import annotations

import numpy as np
import pytest
import torch

nat = pytest.importorskip("spectramr_io")
T = pytest.importorskip("spectramr.data.plane")


def _stage(**kw):
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "SelectMiddleSlice"

        def _plane_options(self):
            return {"include": ["input"]}

    return Shell(**kw)


def _through(copy=True, **entries):
    sub = T.Subject(input=T.ScalarImage(tensor=torch.zeros(1, 4, 3, 5)), file_id="f", **entries)
    return _stage(copy=copy)(sub)


@pytest.mark.parametrize("value", [[1, 0, 2], ["a", 2.5, True], (3, "b", 1.5), [], None,
                                   ["a", None]])
def test_a_flat_list_or_tuple_round_trips(value) -> None:
    out = _through(extra=value)
    assert type(out["extra"]) is type(value) and out["extra"] == value


def test_a_list_reaches_the_stage() -> None:
    sub = T.Subject(_g=T.ScalarImage(tensor=torch.zeros(6, 4, 8, 6, dtype=torch.complex64)),
                    _g_order=[1, 0, 2], _g_context="c", _g_loo="stack", _combine=False,
                    file_id="f0")  # fmt: skip
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Target(NativeStage, Transform):
        _plane_stage = "RepetitionTarget"

        def _plane_options(self):
            return {}

    opts = {"groups": ["_g"], "target_mode": "complex_mean", "public": "_g", "combine": "_combine"}
    out = nat.plane_stage_apply(Target(), sub, overrides=opts)  # raised on a dropped order
    assert {"input", "kspace_reps"} <= set(out.keys())  # the stack consumed the group


@pytest.mark.parametrize(("value", "kind"), [([[1, 2]], "list"), ((1, [2]), "tuple"),
                                             ([1, b"x"], "list"), ([2**70], "list")])  # fmt: skip
def test_a_list_or_tuple_the_plane_cannot_lift_raises_naming_it(value, kind) -> None:
    with pytest.raises(TypeError, match=rf"'extra' is a {kind} the plane cannot lift"):
        _through(extra=value)


@pytest.mark.parametrize("value", [object(), {"a": 1}, np.zeros(3, np.int32), 2**70])
def test_any_other_entry_passes_through_untouched(value) -> None:
    """Without the call's copy (torchio's deepcopy of the subject) the object itself comes back."""
    assert _through(copy=False, extra=value)["extra"] is value


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_float_array_lifts_and_returns_its_values(dtype) -> None:
    value = np.array([[0.25, -1.5], [3.0, 1e-3]], dtype)
    out = _through(copy=False, extra=value)["extra"]
    assert np.array_equal(np.asarray(out), value)
