"""`compiled_features` reports the cargo features of the loaded wheel (the release stamps and asserts it)."""

import spectramr_io as native
from spectramr_io import gpu


def test_compiled_features_is_sorted_and_names_only_known_features():
    feats = native.compiled_features()
    assert feats == sorted(feats) and set(feats) <= {"cuda", "mkl", "parity"}


def test_compiled_features_agrees_with_the_other_build_probes():
    feats = native.compiled_features()
    assert ("cuda" in feats) == gpu.available() == ("cuda" in native.reorient_backends())
    assert ("mkl" in feats) == native.mkl_provenance()["feature"]
