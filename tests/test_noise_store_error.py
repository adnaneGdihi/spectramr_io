"""``CovarianceSettingsMismatch``: a store fitted with other settings raises it, and nothing else does.

Host-side file I/O (``core/noise_store.rs``); no device path exists. The mismatch is a
``ValueError`` subclass with the message the owner's reader gave, so ``except ValueError`` callers
keep working and the new type is the contract instead of a message substring.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import spectramr_io as native
from spectramr_io import noise_fit

FILE = "noise_covariance.json"
COV = np.eye(4, dtype=np.complex64)


@pytest.fixture
def store(tmp_path):
    noise_fit.write_covariances(tmp_path, {"a": ("a01.h5", COV)}, "band", 2)
    return tmp_path


def _edit(root, fn):
    p = root / FILE
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def test_the_type_is_exported_and_a_value_error():
    assert issubclass(native.CovarianceSettingsMismatch, ValueError)


@pytest.mark.parametrize(("policy", "slices"), [("acs", 2), ("band", 8), ("acs", 8)])
def test_other_reader_settings_raise_it_with_both_sides(store, policy, slices):
    with pytest.raises(native.CovarianceSettingsMismatch, match="was fitted with other settings") as e:
        noise_fit.read_covariances(store, policy, slices)
    assert e.value.stored["support_policy"] == "band"
    assert e.value.stored["fit_slices"] == 2
    assert e.value.requested["support_policy"] == policy
    assert e.value.requested["fit_slices"] == slices
    assert e.value.stored["kernel_size"] == e.value.requested["kernel_size"] == 6
    assert str(store / FILE) in str(e.value)


def test_a_writer_merging_into_it_raises_it_and_leaves_the_file(store):
    before = (store / FILE).read_bytes()
    with pytest.raises(native.CovarianceSettingsMismatch):
        noise_fit.write_covariances(store, {"b": ("b01.h5", COV)}, "acs", 2)
    assert (store / FILE).read_bytes() == before


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["calibration"].update(kernel_size=7),
        lambda d: d["calibration"].update(eigen_threshold=0.5),
        lambda d: d["calibration"].update(extra=1),
        lambda d: d["calibration"].pop("acs_size"),
        lambda d: d.update(format=2),
        lambda d: d.pop("support_policy"),
    ],
)
def test_a_header_edited_on_disk_raises_it(store, edit):
    _edit(store, edit)
    with pytest.raises(native.CovarianceSettingsMismatch) as e:
        noise_fit.read_covariances(store, "band", 2)
    assert set(e.value.stored) == set(e.value.requested)


def test_a_missing_stored_setting_is_none(store):
    _edit(store, lambda d: d.pop("support_policy"))
    with pytest.raises(native.CovarianceSettingsMismatch) as e:
        noise_fit.read_covariances(store, "band", 2)
    assert e.value.stored["support_policy"] is None


def test_matching_settings_and_an_absent_store_do_not_raise(store, tmp_path_factory):
    assert set(noise_fit.read_covariances(store, "band", 2)) == {"a"}
    assert noise_fit.read_covariances(tmp_path_factory.mktemp("empty"), "band", 2) == {}


def test_every_other_failure_is_not_it(store, tmp_path_factory):
    def broken(text):
        root = tmp_path_factory.mktemp("broken")
        (root / FILE).write_text(text)
        return root

    good = json.loads((store / FILE).read_text())
    bad_group = {**good, "groups": {"a": {"file": "a.h5", "re": [[1.0, 2.0]], "im": [[0.0, 0.0]]}}}
    for root in (broken("{"), broken("[1]"), broken(json.dumps({**good, "groups": 3})), broken(json.dumps(bad_group))):
        with pytest.raises(ValueError) as e:
            noise_fit.read_covariances(root, "band", 2)
        assert not isinstance(e.value, native.CovarianceSettingsMismatch)
    with pytest.raises(ValueError, match="valid") as e:
        noise_fit.read_covariances(store, "bnad", 2)
    assert not isinstance(e.value, native.CovarianceSettingsMismatch)
    with pytest.raises(ValueError) as e:
        noise_fit.write_covariances(store, {"b": ("b01.h5", np.full((4, 4), np.nan, np.complex64))}, "band", 2)
    assert not isinstance(e.value, native.CovarianceSettingsMismatch)
    # a directory where the file is expected is an OSError, never the mismatch
    d = store.parent / "dirstore"
    (d / FILE).mkdir(parents=True)
    with pytest.raises(OSError):
        noise_fit.read_covariances(d, "band", 2)
