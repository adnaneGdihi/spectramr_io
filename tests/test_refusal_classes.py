"""The binding's one error mapper raises each refusal as the exception class it documents."""

from __future__ import annotations

import pytest

native = pytest.importorskip("spectramr_io")

DOCUMENTED = {
    "UnknownName": "ValueError",
    "Option": "ValueError",
    "Dtype": "TypeError",
    "NotPorted": "NotImplementedError",
    "NoScope": "RuntimeError",
    "NoSeed": "RuntimeError",
    "NeedsPython": "TypeError",
    "Shape": "ValueError",
    "Replay": "ValueError",
    "Owner:OSError": "OSError",
    "Owner:ValueError": "ValueError",
    "Owner:IndexError": "IndexError",
    "Owner:KeyError": "KeyError",
    "Owner:TypeError": "TypeError",
    "Owner:NotImplementedError": "NotImplementedError",
    "Owner:RuntimeError": "RuntimeError",
    "Owner:OverflowError": "OverflowError",
    "Owner:MemoryError": "MemoryError",
}


def test_every_variant_documents_the_class_this_test_names():
    assert dict(native.refusal_samples()) == DOCUMENTED


@pytest.mark.parametrize("variant", sorted(DOCUMENTED))
def test_the_mapper_raises_the_documented_class(variant):
    with pytest.raises(Exception) as raised:
        native.refuse_sample(variant)
    assert type(raised.value).__name__ == DOCUMENTED[variant]


def test_a_sample_that_does_not_exist_is_a_key_error():
    with pytest.raises(KeyError):
        native.refuse_sample("Nope")


def test_a_wrong_pe_axis_is_a_value_error_with_the_owners_text():
    import numpy as np

    x = np.zeros((1, 2, 3, 1), dtype=np.float32)
    with pytest.raises(ValueError, match=r"pe_axis must be one of \['W', 'H'\], got \"x\""):
        native.layout_into(x, np.zeros_like(x), "tio", "canonical", "x")
