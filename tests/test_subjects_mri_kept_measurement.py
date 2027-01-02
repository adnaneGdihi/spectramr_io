"""``KeptMeasurementCheck`` passes a measurement its maps and mask explain, and refuses the rest."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from _sampling_stages import kept


def test_it_states_what_the_sample_keeps():
    record = sio.KeptMeasurementCheck().applied_record()
    assert record["keys"] == "measured_kspace, mask, sensitivity_complex, measurement_grid"
    assert "coil_maps_estimated_from, coil_maps_include_record" in record["maps_repetitions"]


@pytest.mark.parametrize(
    "key", ["measured_kspace", "mask", "sensitivity_complex", "measurement_grid"]
)
def test_a_missing_key_is_refused(key):
    subject = kept()
    del subject[key]
    with pytest.raises(ValueError, match=key):
        sio.KeptMeasurementCheck()(subject)


def test_a_grid_the_measurement_has_left_is_refused():
    subject = kept()
    subject["measurement_grid"] = torch.tensor([8, 12])
    with pytest.raises(ValueError, match="grid"):
        sio.KeptMeasurementCheck()(subject)
