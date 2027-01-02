"""``LoadDWIMetadata`` from ``sio``."""

from __future__ import annotations

import logging

import pytest
from _mri_physics import alone_and_in_compose, rand, sio, subject, torch

STRICT = sio.LoadDWIMetadata(strict=True)


def _subject(tmp_path, **entries):
    return subject(input=rand(1, 4, 4, 1), source_path=str(tmp_path / "dwi.nii.gz"), **entries)


def _write(tmp_path, bval="0 1000", bvec="0 1\n0 0\n0 0\n"):
    (tmp_path / "dwi.bval").write_text(bval)
    (tmp_path / "dwi.bvec").write_text(bvec)


def test_the_table_is_attached(tmp_path):
    _write(tmp_path)
    out = alone_and_in_compose(STRICT, lambda: _subject(tmp_path))
    assert out["b_values"].tolist() == [0, 1000] and out["n_directions"] == 2
    assert out["b_vectors"].tolist() == [[0, 0, 0], [1, 0, 0]]


@pytest.mark.parametrize(
    ("bval", "bvec", "error", "message"),
    [
        (None, None, FileNotFoundError, r"missing \['bval', 'bvec'\]"),
        ("0 1000 1000", "0 1\n0 0\n0 0\n", ValueError, "3 b-values but 2 bvecs"),
    ],
)
def test_bad_sidecars_raise_or_warn(tmp_path, caplog, bval, bvec, error, message):
    if bval is not None:
        _write(tmp_path, bval, bvec)
    with pytest.raises(error, match=message):
        STRICT(_subject(tmp_path))
    with caplog.at_level(logging.WARNING):
        assert "b_values" not in sio.LoadDWIMetadata()(_subject(tmp_path))
    assert "DWI sidecars" in caplog.text


def test_a_table_of_two_rows_is_refused(tmp_path):
    _write(tmp_path, bvec="0 1\n0 0\n")
    with pytest.raises(ValueError, match="3 rows"):
        STRICT(_subject(tmp_path))


def test_own_values_stay_and_no_path_is_refused(tmp_path):
    own = torch.tensor([5.0])
    assert torch.equal(STRICT(_subject(tmp_path, b_values=own))["b_values"], own)
    with pytest.raises(ValueError, match=r"reads no \.bvec file"):
        sio.LoadDWIMetadata(True, needs_vectors=True)(_subject(tmp_path, b_values=own))
    with pytest.raises(ValueError, match="no source file recorded"):
        STRICT(subject(input=rand(1, 4, 4, 1)))
