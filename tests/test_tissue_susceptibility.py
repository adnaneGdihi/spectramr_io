"""The field and the T2* of blood, calcium and iron: a ball in closed form, the signs, a scan."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.blood_products import MAGNETIC, R2_PER_PPM
from spectramr_io.brain_iron import IRON_MG_KG, with_iron
from spectramr_io.haemorrhage import insert_haemorrhage, insert_microbleeds
from spectramr_io.lesion_insert import insert_lesion
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import GAMMA
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_dephasing import with_r2_prime
from spectramr_io.tissue_maps import slab, t2_prime_of
from spectramr_io.tissue_ops import tissue_mask
from spectramr_io.tissue_susceptibility import (
    carry_susceptibility,
    susceptibility_b0,
    susceptibility_map,
)

HZ = GAMMA * 1e-6 * 3.0  # per ppm


def brain(**kw):
    return render(pt.PatientSpec("brain", "healthy", 3), **{"matrix": 112, **kw})


def ball(maps, radius_mm, label="csf", ppm=1.0):
    """Maps of white matter that hold one ball around cell (112, 112), whose cells are 1 mm."""
    y, x = torch.meshgrid(*(torch.arange(224, device=maps.pd.device) - 112,) * 2, indexing="ij")
    inside = x**2 + y**2 < radius_mm**2
    index = {n: maps.label_names.index(n) for n in (label, "white_matter")}
    labels = torch.where(inside, index[label], index["white_matter"]).to(torch.uint8)
    return replace(maps, labels=labels, record={"susceptibility_ppm": {label: ppm}})


@pytest.mark.parametrize("ppm", [1.0, -1.0])
def test_a_ball_has_the_field_of_a_dipole(ppm):
    a, d = 12.0, 25
    maps = ball(brain(), a, ppm=ppm)
    # chi/3 (a/r)^3 (3 cos^2 - 1) outside, nothing inside.
    want = ppm * HZ / 3 * (a / d) ** 3
    across, along = susceptibility_b0(maps), susceptibility_b0(maps, (1.0, 0.0, 0.0))
    assert float(across[112, 112 + d]) == pytest.approx(-want, rel=0.1)
    assert float(along[112, 112 + d]) == pytest.approx(2 * want, rel=0.1)
    assert float(along[112 + d, 112]) == pytest.approx(-want, rel=0.1)
    assert abs(float(across[112, 112])) < 0.03 * HZ


def test_a_stack_holds_the_bodies_it_shows():
    a, d, maps = 12.0, 25, brain()
    layers = []
    for z in range(-9, 10):
        r = math.sqrt(max(a**2 - (2.0 * z) ** 2, 0.0))
        layers.append(replace(ball(maps, r), slice_mm=2.0))
    field = susceptibility_b0(layers)
    assert field.shape == (19, 224, 224)
    want = HZ / 3 * (a / d) ** 3
    assert float(field[9, 112, 112 + d]) == pytest.approx(-want, rel=0.1)
    assert float(field[0, 112, 112]) == pytest.approx(HZ * 2 / 3 * (a / 18) ** 3, rel=0.15)
    whole = slab([replace(m, slice_mm=38.0) for m in layers])
    torch.testing.assert_close(susceptibility_b0(whole), field)


def test_blood_is_paramagnetic_and_calcium_diamagnetic():
    maps = brain()
    y, x = torch.meshgrid(*(torch.arange(224) - 112,) * 2, indexing="ij")
    mask = (x - 45) ** 2 + y**2 < 6**2
    blood = carry_susceptibility(insert_haemorrhage(maps, mask, age_days=2))
    calcium = carry_susceptibility(insert_lesion(maps, mask, kind="calcification", edge_mm=0))
    beside = (112, 112 + 45 + 10)  # across the static field
    assert float(blood.b0_hz[beside]) < -5 and float(calcium.b0_hz[beside]) > 1
    ratio = MAGNETIC["haemorrhage_acute"].chi / MAGNETIC["calcification"].chi
    assert float(blood.b0_hz[beside] / calcium.b0_hz[beside]) == pytest.approx(ratio, rel=0.05)


def test_the_field_is_added_once_and_nothing_changes_without_blood():
    maps = brain()
    assert carry_susceptibility(maps) is maps
    bled = insert_microbleeds(maps, 5, seed=1)
    own = carry_susceptibility(bled).b0_hz
    both = carry_susceptibility(carry_b0(bled, 7.0))
    torch.testing.assert_close(both.b0_hz, own + 7.0)
    with pytest.raises(ValueError, match="already carry"):
        carry_susceptibility(both)


def test_the_dephasing_follows_the_susceptibility_and_the_field():
    bled = insert_microbleeds(brain(), 5, seed=1)
    for field in (1.5, 3.0):
        out = with_r2_prime(replace(bled, field_t=field))
        want = R2_PER_PPM * MAGNETIC["microbleed"].chi * field / 3
        assert out.r2_prime["microbleed"] == pytest.approx(want)
        assert out.record["r2_prime"]["tissues"]["microbleed"]["status"] == "assumption"
    cells = tissue_mask(bled, "microbleed")
    assert float(t2_prime_of(out, None)[cells].max()) == pytest.approx(1e3 / want, rel=1e-5)
    with pytest.raises(ValueError, match="microbleed"):
        with_r2_prime(replace(bled, field_t=3.0), "measured")


def test_a_gradient_echo_loses_blood_and_a_dry_scan_keeps_its_bits():
    maps = brain(matrix=64)
    y, x = torch.meshgrid(*(torch.arange(128) - 64,) * 2, indexing="ij")
    mask = (x - 25) ** 2 + y**2 < 5**2
    acute = insert_haemorrhage(maps, mask, age_days=2)
    seq = parsed_sequence(
        "gradient_echo", matrix=(64, 64), fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=5.0,
        tr_ms=1000.0, te_ms=20.0, flip_deg=60.0, dummies=1,
    )  # fmt: skip
    ones = torch.ones((1, *maps.pd.shape), dtype=torch.complex64)
    scanner = ScannerCondition(3.0, n_coils=1, coil_maps=ones, coil_seed=None)

    def image(m):
        k = scan(seq, m, scanner).signal.reshape(64, 64)
        return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(k))).abs()

    plain, dephased = image(acute), image(with_r2_prime(acute))
    spot = torch.nn.functional.avg_pool2d(mask[None].float(), 2)[0] == 1
    spots = [m[spot] for m in (plain, dephased)]
    if float(spots[1].mean()) > 0.2 * float(spots[0].mean()):  # the transform may mirror the object
        spots = [m.flip(0, 1)[spot] for m in (plain, dephased)]
    # exp(-20 ms * 185 1/s) of the signal is left.
    assert float(spots[1].mean()) < 0.2 * float(spots[0].mean())
    fields = image(carry_susceptibility(acute))
    assert not torch.equal(fields, plain)
    assert torch.equal(image(carry_susceptibility(maps)), image(maps))


def test_iron_names_the_nuclei_and_scales():
    maps = brain()
    out = with_iron(maps)
    deep = tissue_mask(maps, "deep_grey")
    assert torch.equal(tissue_mask(out, *IRON_MG_KG), deep) and torch.equal(out.t2_ms, maps.t2_ms)
    assert all(tissue_mask(out, name).sum() > 50 for name in IRON_MG_KG)
    rates = with_r2_prime(out).r2_prime
    assert rates["globus_pallidus"] > rates["putamen"] > rates["caudate"] > rates["thalamus"]
    assert rates["globus_pallidus"] == pytest.approx(142 * 0.155)
    more = with_iron(maps, {"putamen": 2.0})
    want = MAGNETIC["putamen"].chi + 0.00089 * 160
    assert with_r2_prime(more).r2_prime["putamen"] == pytest.approx(142 * want)
    assert float(susceptibility_map(more).max()) == pytest.approx(want)
    assert more.record["iron_load"] == {**dict.fromkeys(IRON_MG_KG, 1.0), "putamen": 2.0}
    field = carry_susceptibility(more).b0_hz
    assert float(field.abs().max()) > 5


def test_iron_refuses_by_name():
    maps = brain()
    with pytest.raises(ValueError, match="unknown nucleus"):
        with_iron(maps, {"red_nucleus": 2.0})
    with pytest.raises(ValueError, match="finite and not negative"):
        with_iron(maps, -1.0)
    with pytest.raises(ValueError, match="rendered brain"):
        with_iron(replace(maps, record={}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    def field(device):
        maps = with_iron(brain(device=device))
        stack = render_volume(pt.PatientSpec("brain", "healthy", 3), matrix=112, fov_mm=224,
                              slices=5, slice_mm=3.0, field_t=3.0, device=device)  # fmt: skip
        return susceptibility_b0(maps), susceptibility_b0(insert_microbleeds(stack, 9, seed=1))

    for a, b in zip(field("cpu"), field("cuda"), strict=True):
        assert b.is_cuda
        torch.testing.assert_close(a, b.cpu(), rtol=1e-3, atol=2e-2)
