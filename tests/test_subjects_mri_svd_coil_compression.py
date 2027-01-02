"""``SVDCoilCompressionOnInput``: few virtual coils hold the energy of correlated coils."""

from __future__ import annotations

import pytest
from _mri_coil_cases import C, H, W, coil_subject, sio, torch


@pytest.mark.parametrize("solver", ["svd", "eigh"])
def test_the_virtual_coils_hold_the_largest_energy_three_can(solver):
    raw = coil_subject(maps=False)
    out = sio.Compose([sio.SVDCoilCompressionOnInput(3, basis_solver=solver)])(raw)
    for key in ("input", "target", "kspace"):
        assert out[key].data.shape == (3, H, W, 2)
    u = torch.linalg.svdvals(raw["input"].data[..., 0].flatten(1)).square()
    first = out["input"].data[..., 0].abs().square().sum()
    torch.testing.assert_close(first, u[:3].sum(), rtol=1e-4, atol=0)
    assert torch.equal(out["mask"].data, raw["mask"].data)
    assert "physical_coils=4;identity=false" in out["coil_compression"]


def test_the_record_states_the_declaration():
    assert sio.SVDCoilCompressionOnInput(2, calibration_lines=8).applied_record() == {
        "method": "svd",
        "applied": "per_sample",
        "per_sample_key": "coil_compression",
        "num_virtual_coils": "2",
        "calibration_lines": "8",
        "basis_solver": "svd",
    }
    assert sio.SVDCoilCompressionOnInput().applied_record()["calibration_lines"] == "full_fov"


@pytest.mark.parametrize(
    "kw", [{"num_virtual_coils": 0}, {"calibration_lines": 0}, {"basis_solver": "qr"}]
)
def test_a_bad_option_is_refused_at_construction(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        sio.SVDCoilCompressionOnInput(**kw)


def test_more_virtual_coils_than_coils_leave_the_data():
    raw = coil_subject(maps=False)
    out = sio.SVDCoilCompressionOnInput(C + 1)(raw)
    assert torch.equal(out["input"].data, raw["input"].data)
