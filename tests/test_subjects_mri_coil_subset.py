"""``CoilDropout`` and ``CoilSubset``: dropped coils are zero and the maps keep unit RSS."""

from __future__ import annotations

import pytest
from _mri_coil_cases import C, coil_subject, run, sio, torch


def test_a_subset_zeroes_the_other_coils_and_renormalises_the_maps():
    raw = coil_subject(cov=True)
    stage = sio.CoilSubset(keep=[0, 2])
    out = stage(raw)
    keep = torch.tensor([True, False, True, False])
    assert torch.equal(out["coil_keep"], keep)
    for key in ("input", "target", "kspace"):
        assert torch.equal(out[key].data[keep], raw[key].data[keep])
        assert not out[key].data[~keep].any()
    rss = out["sensitivity_complex"].data.abs().square().sum(0)
    torch.testing.assert_close(rss, torch.ones_like(rss))
    assert torch.equal(out["target_full_coil"].data, raw["target"].data)
    assert not out["noise_covariance"][1].any()
    assert torch.equal(out["mask"].data, raw["mask"].data)
    assert stage.applied_record()["publishes"] == "coil_keep, target_full_coil"


def test_reference_subset_keeps_no_full_target():
    stage = sio.CoilSubset(keep=[1], reference="subset")
    assert "target_full_coil" not in stage(coil_subject())
    assert stage.applied_record() == {
        "keep": "1",
        "dropped_coils": "zeroed in every coil key; maps unit coil-RSS; Sigma rows/cols zero",
        "publishes": "coil_keep",
        "reference": "subset",
    }


def test_dropout_is_a_function_of_the_seed_and_the_sample():
    stage = sio.Compose([sio.CoilDropout(probability=0.7, min_coils=2)])
    kept = [run(stage, coil_subject(), f"s{i}")["coil_keep"] for i in range(20)]
    again = [run(stage, coil_subject(), f"s{i}")["coil_keep"] for i in range(20)]
    assert all(torch.equal(a, b) for a, b in zip(kept, again, strict=True))
    assert {int(k.sum()) for k in kept} == {2, 3, C}


def test_dropout_without_a_seed_raises():
    sio.seed(None)
    with pytest.raises(RuntimeError, match="draw_scope"):
        sio.CoilDropout(probability=0.5)(coil_subject())


def test_the_dropout_record_states_the_draw():
    record = sio.CoilDropout(probability=0.25, min_coils=3).applied_record()
    assert (record["probability"], record["min_coils"]) == ("0.25", "3")


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: sio.CoilSubset(keep=[]), "keep"),
        (lambda: sio.CoilSubset(keep=[0, 0]), "keep"),
        (lambda: sio.CoilSubset(keep=[0], reference="none"), "reference must be one of"),
        (lambda: sio.CoilDropout(probability=1.5), "probability"),
        (lambda: sio.CoilDropout(probability=0.5, min_coils=0), "min_coils"),
    ],
)
def test_a_bad_option_is_refused_at_construction(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_a_coil_the_subject_has_not_is_refused():
    with pytest.raises(ValueError, match="coil"):
        sio.CoilSubset(keep=[0, C])(coil_subject())


@pytest.mark.xfail(strict=True, reason="the host loader's native collate keeps the source's keys")
def test_a_host_loader_serves_what_the_stage_adds():
    dataset = sio.SubjectsDataset([coil_subject()] * 2, transform=sio.CoilSubset(keep=[0, 2]))
    batch = next(iter(sio.SubjectsLoader(dataset, batch_size=2)))
    assert {"coil_keep", "target_full_coil"} <= batch.keys()
