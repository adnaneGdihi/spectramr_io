"""``ESPIRiTSensitivityTransform``: the maps of a simulated scan, the caches and the refusals."""

from __future__ import annotations

import pickle

import pytest
from _mri_coil_cases import ESPIRIT, coil_maps, coil_subject, sio, torch


def test_the_maps_are_the_simulated_ones_up_to_a_phase():
    out = sio.Compose([sio.ESPIRiTSensitivityTransform(**ESPIRIT)])(coil_subject(maps=False))
    got, want = out["sensitivity_complex"].data, coil_maps()
    overlap = (got * want.conj()).sum(0).abs()
    # The maps do not wrap round the field of view, so the calibration is off at its rim.
    assert overlap.median() > 0.995
    assert overlap[6:-6, 6:-6].min() > 0.95
    torch.testing.assert_close(out["sensitivity"].data, got.abs())


def test_a_scan_is_calibrated_once():
    stage = sio.ESPIRiTSensitivityTransform(**ESPIRIT)
    first, second = (stage(coil_subject(maps=False)) for _ in range(2))
    assert stage.cached_scans == 1 and stage.disk_stats() is None
    assert torch.equal(first["sensitivity_complex"].data, second["sensitivity_complex"].data)
    assert pickle.loads(pickle.dumps(stage)).cached_scans == 0


def test_the_disk_cache_serves_a_second_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPS_AT", str(tmp_path))
    kw = {**ESPIRIT, "cache_dir": "$MAPS_AT/maps"}
    made = sio.ESPIRiTSensitivityTransform(**kw)
    want = made(coil_subject(maps=False))["sensitivity_complex"].data
    again = sio.ESPIRiTSensitivityTransform(**kw)
    got = again(coil_subject(maps=False))["sensitivity_complex"].data
    assert torch.equal(got, want)
    assert made.cache_dir == str(tmp_path / "maps")
    assert again.disk_stats() != made.disk_stats()
    assert again.applied_record()["map_cache_dir"] == made.cache_dir


@pytest.mark.parametrize(
    ("keys", "masked"),
    [
        (("input",), "always"),
        (("kspace", "input"), "only when kspace is absent"),
        (("kspace_raw", "kspace", "input"), "only when kspace_raw and kspace are absent"),
        (("kspace",), "never"),
    ],
)
def test_the_record_says_when_a_masked_input_is_read(keys, masked):
    record = sio.ESPIRiTSensitivityTransform(keys=keys).applied_record()
    assert record["calibrates_from_loader_masked_input"] == masked
    assert record["calibration_window"] == "centre 24x24" and "map_cache_dir" not in record


def test_refusals(monkeypatch):
    monkeypatch.delenv("NO_SUCH_DIR", raising=False)
    with pytest.raises(ValueError, match="environment variable that is not set"):
        sio.ESPIRiTSensitivityTransform(cache_dir="$NO_SUCH_DIR/maps")
    with pytest.raises(ValueError, match="loader_chain"):
        sio.ESPIRiTSensitivityTransform(loader_chain="NEITHER")
    with pytest.raises(ValueError, match="cache_max_mb"):
        sio.ESPIRiTSensitivityTransform(cache_max_mb=-1.0)
    with pytest.raises(ValueError):
        sio.ESPIRiTSensitivityTransform(keys=("absent",))(coil_subject(maps=False))
