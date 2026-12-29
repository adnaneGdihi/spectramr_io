"""The R2' of a patient's tissue against the T2* it was taken from, in every way to scan it.
SIMULATED data."""

import dataclasses
import math

import pytest
import torch
from spectramr_io.functional_paradigm import blocks
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.functional_tissue import OTHER_3T, chosen_t2_prime
from spectramr_io.patient_twin import PatientSpec, disease_masks, render_patient
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_dephasing import LESIONS, t2_star, with_r2_prime
from spectramr_io.tissue_maps import slab
from spectramr_io.tissue_micro import uptake
from spectramr_io.tissue_ops import tissue_mask

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
N = 32


def patient(
    anatomy="brain", pathology="healthy", field=3.0, device="cpu", matrix=N, fov=None, **kw
):
    fov = fov or {"brain": 224.0, "knee": 160.0}.get(anatomy, 380.0)
    spec = PatientSpec(anatomy, pathology, 1, **kw)
    return render_patient(spec, matrix=matrix, fov_mm=fov, field_t=field, device=device)


def scanner(maps, field=3.0, **kw):
    ones = torch.ones((1, *maps.pd.shape), dtype=torch.complex64, device=maps.pd.device)
    return ScannerCondition(field, n_coils=1, coil_maps=ones, coil_seed=None, **kw)


def gradient_echo(maps, te_ms):
    return parsed_sequence(
        "gradient_echo", matrix=(8, 8), fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=5.0,
        tr_ms=8000.0, te_ms=te_ms, flip_deg=90.0, dummies=1,
    )  # fmt: skip


def only(maps, name):
    """``maps`` of one tissue, without its chemical shift, on a grid of 8 x 8 voxels."""
    mask = tissue_mask(maps, name)
    assert mask.any()
    return dataclasses.replace(maps, pd=maps.pd * mask, ppm=maps.ppm * 0, oversample=2 * N // 8)


def decay_ms(maps, run, echoes):
    """The decay time of the summed signal, whose sample at the centre of k-space lies at the echo."""
    size = []
    for te in echoes:
        out = run(gradient_echo(maps, te), maps, scanner(maps, maps.field_t))
        size.append(float(out.signal.abs().max()))
    return (echoes[1] - echoes[0]) / math.log(size[0] / size[1])


RUNS = {
    "cells": lambda q, m, s: play(q, m, s, matrix=(8, 8), noise_seed=None),
    "tissues": lambda q, m, s: play(q, m, s, matrix=(8, 8), noise_seed=None, method="tissues"),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", RUNS)
@pytest.mark.parametrize(
    ("anatomy", "field", "tissue", "want"),
    [
        ("brain", 3.0, "cortical_grey", 59.7),
        ("brain", 3.0, "white_matter", 54.6),
        ("brain", 7.0, "deep_grey", 23.3),
        ("abdomen", 3.0, "liver", 14.5),
        ("abdomen", 1.5, "liver", 25.5),
        ("abdomen", 3.0, "renal_medulla", 35.4),
        ("heart", 3.0, "myocardium", 33.3),
        ("knee", 3.0, "cartilage", 26.7),
        ("prostate", 3.0, "prostate_peripheral", 35.9),
    ],
)
def test_two_gradient_echoes_of_the_patient_give_the_measured_t2_star(
    anatomy, field, tissue, want, method, device
):
    maps = patient(anatomy, field=field, device=device)
    plain = decay_ms(only(maps, tissue), RUNS[method], (8.0, 24.0))
    t2 = float(maps.t2_ms[tissue_mask(maps, tissue)].median())
    assert plain == pytest.approx(t2, rel=0.03)
    # The T2 of the cells varies about the median the rate was taken with.
    got = decay_ms(only(with_r2_prime(maps), tissue), RUNS[method], (8.0, 24.0))
    assert got == pytest.approx(want, rel=0.03) and got < 0.95 * plain


@pytest.mark.parametrize("device", DEVICES)
def test_the_centre_of_a_spin_echo_does_not_change(device):
    maps = patient(device=device)
    seq = parsed_sequence(
        "spin_echo", matrix=(N, N), fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=40.0,
        tr_ms=4000.0, te_ms=60.0,
    )  # fmt: skip
    scan_on = scanner(maps)
    held = with_r2_prime(maps)
    still = dataclasses.replace(held, r2_prime=dict.fromkeys(maps.label_names, 0.0))
    for seed in (None, 4):
        want = scan(seq, maps, scan_on, noise_seed=seed).kspace
        got = scan(seq, still, scan_on, noise_seed=seed).kspace
        assert (got - want).abs().max() < 3e-5 * want.abs().max()
    for run in (
        lambda m: play(seq, m, scan_on, matrix=(N, N), noise_seed=None).signal.reshape(N, N),
        lambda m: scan(seq, m, scan_on, noise_seed=None).kspace.reshape(N, N),
    ):
        before, after = run(maps), run(held)
        peak = before.abs().max()
        assert (after - before)[:, N // 2].abs().max() < 3e-6 * peak
        assert (after - before)[N // 2, 0].abs() > 1e-5 * peak


@pytest.mark.parametrize("device", DEVICES)
def test_the_closed_forms_agree_with_the_engine(device):
    maps = with_r2_prime(patient(device=device))
    seq = parsed_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=20.0,
        tr_ms=8000.0, te_ms=30.0, flip_deg=60.0, dummies=3,
    )  # fmt: skip
    on = dataclasses.replace(scanner(maps), b0_hz=3.0)
    want = play(seq, maps, on, matrix=(N, N), noise_seed=None, min_amplitude=1e-6).signal
    got = scan(seq, maps, on, noise_seed=None).kspace.reshape(want.shape)
    assert (got - want).abs().max() < 1e-3 * want.abs().max()
    plain = scan(
        seq, with_r2_prime(maps, None),
        dataclasses.replace(on, errors=ScannerErrors(slice_profile="small_tip")), noise_seed=None,
    ).kspace  # fmt: skip
    less = scan(
        seq, maps, dataclasses.replace(on, errors=ScannerErrors(slice_profile="small_tip")),
        noise_seed=None,
    ).kspace  # fmt: skip
    assert less.abs().max() < 0.95 * plain.abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_a_volume_takes_the_rate_of_every_layer(device):
    from spectramr_io.patient_volume import render_volume

    stack = render_volume(
        PatientSpec("brain", "healthy", 2), matrix=16, fov_mm=224.0, slices=4, slice_mm=5.0,
        field_t=3.0, device=device,
    )  # fmt: skip
    seq = parsed_sequence(
        "gradient_echo", matrix=(16, 16), fov_mm=(224.0, 224.0), slice_mm=20.0, dwell_us=20.0,
        tr_ms=9000.0, te_ms=25.0, flip_deg=40.0, dummies=2, partitions=4,
    )  # fmt: skip
    held = with_r2_prime(stack)
    kw = {"matrix": (4, 16, 16), "slab_mm": 20.0, "noise_seed": None}
    on = ScannerCondition(3.0, n_coils=1, coil_seed=1)
    given = torch.stack([with_r2_prime(stack)[i].r2_prime and prime(held[i]) for i in range(4)])
    for run in (play_volume, scan_volume):
        got = run(seq, held, on, **kw).signal
        assert torch.equal(got, run(seq, stack, on, t2_prime_ms=given, **kw).signal)
        # A map that is given wins, and nothing is added to it.
        assert torch.equal(got, run(seq, held, on, t2_prime_ms=given, **kw).signal)
        assert got.abs().max() < 0.95 * run(seq, stack, on, **kw).signal.abs().max()
    want = play_volume(seq, held, on, min_amplitude=1e-6, **kw).signal
    assert (scan_volume(seq, held, on, **kw).signal - want).abs().max() < 2e-3 * want.abs().max()


def prime(maps):
    """T2' in ms from the record, one tissue after the other."""
    out = torch.full_like(maps.pd, 1e12)
    for name, row in maps.record["r2_prime"]["tissues"].items():
        if row["r2_prime_per_s"] > 0:
            rate = torch.tensor(row["r2_prime_per_s"], dtype=torch.float32)
            out[maps.labels == maps.label_names.index(name)] = float(1e3 / rate)
    return out


def test_a_functional_series_reads_the_same_table():
    maps = patient(matrix=32)
    spec = FunctionalSpec(blocks(on_s=6, off_s=6, count=1), 1, radius_mm=20)
    kw = {"protocol": FunctionalProtocol(1, matrix=(16, 16), tr_s=3.0, te_ms=30.0), "spec": spec}
    maps = dataclasses.replace(maps, oversample=4)
    on = ScannerCondition(3.0, n_coils=1, coil_seed=1)
    a = functional_series(maps, on, noise_seed=None, **kw)
    b = functional_series(with_r2_prime(maps), on, noise_seed=None, **kw)
    assert (a.kspace - b.kspace).abs().max() < 1e-6 * a.kspace.abs().max()
    (mine,), (all_of_them,) = (r.record["r2_prime_published"] for r in (a, b))
    assert set(mine) == {"cortical_grey", "deep_grey", "white_matter"}
    assert all(all_of_them[n] == row for n, row in mine.items())
    for other in ("assumed", False):
        with pytest.raises(ValueError, match="the maps have one already"):
            functional_series(with_r2_prime(maps), on, noise_seed=None, r2_prime=other, **kw)


def test_lesions_have_a_stated_rate():
    maps = patient(pathology="multiple_sclerosis", matrix=160)
    held = with_r2_prime(maps)
    rates, note = held.r2_prime, held.record["r2_prime"]["tissues"]
    assert disease_masks(maps)["multiple_sclerosis"].any()
    assert rates["ms_lesion"] == pytest.approx(0.85 * rates["white_matter"])
    assert note["ms_lesion"]["status"] == "rule" and note["ms_lesion"]["doi"]
    lesion = tissue_mask(maps, "ms_lesion")
    assert chosen_t2_prime(held, "published")[lesion].unique().item() == pytest.approx(
        1e3 / rates["ms_lesion"], rel=1e-5
    )
    # A functional series of maps without the option keeps the rate it had.
    assert chosen_t2_prime(maps, "published")[lesion].unique().item() == pytest.approx(
        1e3 / OTHER_3T, rel=1e-5
    )
    stroke = with_r2_prime(patient(pathology="stroke", stage="acute", matrix=160))
    assert stroke.r2_prime["stroke"] == stroke.r2_prime["white_matter"]
    assert stroke.record["r2_prime"]["tissues"]["stroke"]["status"] == "assumption"
    cancer = with_r2_prime(patient("prostate", "cancer", matrix=192, fov=300.0))
    assert cancer.record["r2_prime"]["tissues"]["prostate_cancer"]["value"] == 38.5
    for name in LESIONS:
        # A host is a healthy tissue; the record marks one that no row measures as assumed.
        assert LESIONS[name].grew_in in set(maps.label_names) - set(LESIONS)
    spec = PatientSpec("brain", "epilepsy_sclerosis", 1)
    sick = with_r2_prime(render_patient(spec, matrix=160, fov_mm=224.0, field_t=3.0, slice_index=-4))
    assert sick.record["r2_prime"]["tissues"]["hippocampal_sclerosis"]["status"] == "assumption"


def test_a_rate_that_would_be_negative_is_zero_and_said():
    row = with_r2_prime(patient(field=1.5)).record["r2_prime"]["tissues"]["white_matter"]
    assert row["clipped"] and row["r2_prime_per_s"] == 0.0 and row["value"] == 71.7
    assert not with_r2_prime(patient()).record["r2_prime"]["tissues"]["white_matter"]["clipped"]


def test_what_was_not_measured_is_refused_by_name():
    with pytest.raises(ValueError, match=r"no T2\* was measured at 3.0 T for .*fat"):
        with_r2_prime(patient(), "measured")
    with pytest.raises(ValueError, match="source is one of"):
        with_r2_prime(patient(), "typical")
    maps = patient("abdomen", field=0.55)
    assert t2_star("liver", 0.55) is None and t2_star("spleen", 3.0) is None
    assert t2_star("liver", 2.0).status == "interpolated"
    rows = with_r2_prime(maps).record["r2_prime"]["tissues"]
    assert rows["liver"]["status"] == "assumption"
    assert rows["liver"]["r2_prime_per_s"] == pytest.approx(0.55)


def test_the_rate_stays_with_the_tissue():
    maps = patient(pathology="tumour", matrix=128)
    held = with_r2_prime(maps)
    # Contrast agent shortens T2 and leaves R2', so R2* rises by the change of R2 alone.
    assert uptake(held, 5.0).r2_prime == held.r2_prime
    assert with_r2_prime(held, None).r2_prime is None
    assert "r2_prime" not in with_r2_prime(held, None).record
    seq = gradient_echo(maps, 10.0)
    with pytest.raises(ValueError, match="use with_r2_prime on all"):
        slab_of = [held, maps]
        play_volume(
            seq, slab_of, scanner(maps), matrix=(2, 8, 8), slab_mm=2 * maps.slice_mm,
            noise_seed=None,
        )  # fmt: skip
    with pytest.raises(ValueError, match="differ in r2_prime"):
        slab([held, maps])
    assert slab([held, held]).r2_prime == held.r2_prime
    thick = with_r2_prime(slab([maps, maps]))
    assert thick.r2_prime == held.r2_prime and thick.layers[1].r2_prime == held.r2_prime
    grown = dataclasses.replace(held, r2_prime={"white_matter": 5.0})
    with pytest.raises(ValueError, match="the maps changed since with_r2_prime"):
        play(seq, grown, scanner(maps), matrix=(8, 8), noise_seed=None)
