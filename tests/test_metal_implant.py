"""The field of metal against the closed forms of a ball and of a magnetised cylinder, and what an implant does
to the maps and to a scan."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from _twin_helpers import sequence
from spectramr_io import metal_implant as mi
from spectramr_io import patient_twin as pt
from spectramr_io.implant_shapes import (
    IMPLANTS,
    METALS,
    TISSUE_PPM,
    Ball,
    Cup,
    Implant,
    Rod,
    implant,
)
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan

TITANIUM = METALS["titanium"].ppm - TISSUE_PPM


def rays(direction, distances):
    d = torch.tensor(direction, dtype=torch.float32)
    return (d / d.norm())[:, None] * torch.tensor(distances)[None]


@pytest.mark.parametrize("b0", [(0, 0, 1), (0, 1, 0), (1, 0, 2)])
def test_a_ball_makes_a_dipole_near_and_far(b0):
    radius, at = 8.0, (12.0, -5.0, 3.0)
    ball = Implant("ball", (Ball("titanium", at, radius),))
    along = torch.tensor(b0, dtype=torch.float32) / math.hypot(*b0)
    for direction in ((0, 0, 1), (1, 0, 0), (1, 1, 1), (0.2, -1, 0.4)):
        far = rays(direction, [11.0, 15.0, 25.0, 60.0, 150.0])
        got = mi.implant_shift(ball, far + torch.tensor(at)[:, None], b0)
        r = far.norm(dim=0)
        cosine = (far * along[:, None]).sum(0) / r
        size = TITANIUM / 3 * (radius / r) ** 3
        want = size * (3 * cosine**2 - 1)
        assert float(((got - want) / size).abs().max()) < 0.08, direction
    inside = mi.implant_shift(ball, torch.tensor(at)[:, None], b0)
    assert float(inside.abs()) < 0.01 * TITANIUM


def test_a_rod_along_the_field_is_a_magnetised_cylinder_on_its_axis():
    radius, length = 6.0, 60.0
    rod = Implant("rod", (Rod("titanium", (0, 0, -length / 2), (0, 0, length / 2), radius),))
    z = torch.tensor([36.0, 42.0, 55.0, 90.0])
    where = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z])
    got = mi.implant_shift(rod, where, (0, 0, 1), cells=192)
    a, b = z + length / 2, z - length / 2
    want = (
        TITANIUM
        / 2
        * (a / torch.hypot(a, torch.tensor(radius)) - b / torch.hypot(b, torch.tensor(radius)))
    )
    torch.testing.assert_close(got, want, rtol=0.06, atol=0.02)


def test_a_rod_across_the_field_is_the_infinite_cylinder_beside_its_middle():
    radius = 6.0
    rod = Implant("rod", (Rod("titanium", (0, 0, -70), (0, 0, 70), radius),))
    angle = torch.tensor([0.0, 0.5, 1.0, math.pi / 2])
    r = 12.0
    where = torch.stack([r * angle.cos(), r * angle.sin(), torch.zeros(4)])
    got = mi.implant_shift(rod, where, (1, 0, 0), cells=192)
    want = TITANIUM / 2 * (radius / r) ** 2 * torch.cos(2 * angle)
    torch.testing.assert_close(got, want, rtol=0, atol=0.06 * TITANIUM / 8)


def test_the_solids_have_their_volume():
    axis = torch.arange(-20, 20, 0.5) + 0.25
    where = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"))
    for part, want in (
        (Ball("titanium", (1, 0, 0), 9.0), 4 / 3 * math.pi * 9**3),
        (Rod("titanium", (-8, 0, 0), (6, 8, 0), 4.0), math.pi * 16 * math.hypot(14, 8)),
        (Cup("titanium", (0, 0, 0), 12.0, 3.0, (0, 0, 1)), 2 / 3 * math.pi * (12**3 - 9**3)),
    ):
        got = float((part.distance(where) <= 0).sum()) * 0.125
        assert got == pytest.approx(want, rel=0.02)


def brain():
    return render(pt.PatientSpec("brain", "healthy", 3))


def test_the_metal_is_dark_and_the_field_goes_with_the_maps():
    maps = brain()
    clip = implant("aneurysm_clip", (20.0, -10.0, 0.0))
    got = mi.with_implant(maps, clip)
    metal = got.maps.labels == got.maps.label_names.index("metal")
    assert bool(metal.any()) and float(got.maps.pd[metal].abs().max()) == 0.0
    assert torch.equal(got.maps.pd[~metal], maps.pd[~metal])
    assert torch.equal(got.maps.t1_ms[~metal], maps.t1_ms[~metal])
    assert got.maps.record["implants"][0]["susceptibility_ppm"] == {"titanium": 182.0}
    assert bool((got.b1_scale == 1).all())
    twice = mi.with_implant(got.maps, clip)
    torch.testing.assert_close(twice.maps.b0_hz, 2 * got.maps.b0_hz)
    # Steel is stronger, and the field scales with the main field.
    steel = mi.with_implant(
        maps, implant("aneurysm_clip", (20.0, -10.0, 0.0), metal="stainless_steel")
    )
    ratio = (6000 - TISSUE_PPM) / (182 - TISSUE_PPM)
    torch.testing.assert_close(steel.maps.b0_hz, ratio * got.maps.b0_hz, rtol=1e-3, atol=1e-2)


def test_a_scan_shifts_along_the_readout_and_loses_signal():
    seq = sequence(ny=32, nx=32)
    small = render(pt.PatientSpec("brain", "healthy", 3), matrix=32)
    put = mi.with_implant(small, implant("dental_crown", (0.0, 0.0, -3.0)))
    unit = ScannerCondition(3.0, n_coils=1, coil_seed=None)

    def image(maps, how):
        return torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(scan(seq, maps, how, noise_seed=None).kspace[0]))
        ).abs()

    hole = replace(put.maps, b0_hz=None)
    dark, bent = image(hole, unit), image(put.maps, unit)
    faded = image(put.maps, replace(unit, b0_spread_hz=put.b0_spread_hz))
    moved = (bent - dark).abs()
    near = float(moved[12:20, 12:20].mean())
    assert near > 5 * float(moved[0:6].mean()) and near > 0.02 * float(dark.max())
    assert float(faded[12:20, 12:20].sum()) < float(bent[12:20, 12:20].sum())


def test_a_volume_has_the_field_of_each_of_its_slices():
    stack = render_volume(
        pt.PatientSpec("brain", "healthy", 3),
        matrix=64,
        fov_mm=224,
        slices=3,
        slice_mm=5.0,
        field_t=3.0,
    )
    screw = implant("screw", (10.0, 0.0, 2.0), side=-1)
    got = mi.with_implant(stack, screw)
    assert got.b0_spread_hz.shape == (3, 3, 128, 128) and got.b1_scale.shape == (3, 128, 128)
    one = mi.with_implant(stack[2], screw)
    torch.testing.assert_close(got.maps[2].b0_hz, one.maps.b0_hz, rtol=0, atol=1e-2)


def test_shielding_falls_with_the_distance_from_the_metal():
    maps = brain()
    got = mi.with_implant(maps, implant("aneurysm_coil", (0.0, 0.0, 0.0)), rf_shielding=(0.6, 4.0))
    metal = got.maps.labels == got.maps.label_names.index("metal")
    assert float(got.b1_scale[metal].max()) == pytest.approx(0.4)
    assert float(got.b1_scale.min()) == pytest.approx(0.4) and float(got.b1_scale[0, 0]) > 0.999


@pytest.mark.parametrize("kind", sorted(IMPLANTS))
def test_every_device_has_a_field_in_its_neighbourhood(kind):
    device = implant(kind, (0.0, 0.0, 0.0))
    (x, y, z), reach = device.box()
    where = torch.tensor([[x], [y], [z + reach + 2.0]])
    assert float(mi.implant_shift(device, where, (0, 0, 1)).abs()) > 1e-3


def test_refusals_name_the_way_out():
    with pytest.raises(ValueError, match="no implant 'pacemaker'"):
        implant("pacemaker", (0, 0, 0))
    with pytest.raises(ValueError, match="no metal 'iron'"):
        implant("screw", (0, 0, 0), metal="iron")
    with pytest.raises(ValueError, match="no parts"):
        Implant("nothing", ())
    maps = brain()
    clip = implant("aneurysm_clip", (0, 0, 0))
    bare = replace(maps, record={})
    with pytest.raises(ValueError, match="give b0"):
        mi.with_implant(bare, clip)
    with pytest.raises(ValueError, match="give z_mm"):
        mi.with_implant(bare, clip, b0=(0, 0, 1))
    with pytest.raises(ValueError, match="rf_shielding is"):
        mi.with_implant(maps, clip, rf_shielding=(2.0, 1.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_makes_the_field_of_the_cpu():
    maps = brain()
    device = implant("dental_crown", (10.0, 5.0, -3.0))
    host = mi.with_implant(maps, device, rf_shielding=(0.5, 5.0))
    moved = {
        n: getattr(maps, n).cuda()
        for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
    }
    got = mi.with_implant(replace(maps, **moved), device, rf_shielding=(0.5, 5.0))
    assert got.maps.b0_hz.is_cuda and got.b0_spread_hz.is_cuda and got.b1_scale.is_cuda
    top = float(host.maps.b0_hz.abs().max())
    torch.testing.assert_close(got.maps.b0_hz.cpu(), host.maps.b0_hz, rtol=0, atol=2e-3 * top)
    torch.testing.assert_close(got.b1_scale.cpu(), host.b1_scale, rtol=0, atol=1e-5)
    assert torch.equal(got.maps.labels.cpu(), host.maps.labels)
