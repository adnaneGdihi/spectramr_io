"""The bioheat equation against closed forms, the dose, the needle, and the temperature that thermometry finds."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import ablation as ab
from spectramr_io import patient_twin as pt
from spectramr_io import sequence_library as sl
from spectramr_io import tissue_heating as th
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.spectroscopy_engine import cell_positions
from test_spectroscopy import DEVICES, uniform

N, FOV = 64, 192.0
QUIET = th.Thermal(1000.0, 3600.0, 0.5, 0.0)


def liver(device="cpu"):
    spec = pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0)
    return pt.render_patient(spec, matrix=N, fov_mm=384.0, field_t=1.5, device=device)


def plain(perfusion=0.0, device="cpu"):
    maps = uniform("liver" if perfusion else "white_matter", device)
    return replace(maps, fov_mm=(64.0, 64.0)), {maps.label_names[int(maps.labels[0, 0])]: replace(QUIET, perfusion=perfusion)}  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
def test_a_spot_spreads_as_a_gaussian(device):
    """After a short pulse of ``Q`` the rise is ``Q dt / c`` times ``s^2 / (s^2 + 2 D t)`` at the centre of a plane."""
    maps, thermal = plain(device=device)
    spot = th.Spot((0.0, 0.0, 0.0), (4.0, 4.0, 1e6), 10.0, (0.0, 0.5))
    out = th.heat(maps, [spot], [0.5, 30.0, 60.0], thermal=thermal, z_mm=[0.0], step_s=0.25)
    r2 = (cell_positions(maps)[:2] ** 2).sum(0)
    d = 0.5 / 3.6e6 * 1e6
    for i, t in ((1, 29.75), (2, 59.75)):
        wide = 16.0 + 2 * d * t
        want = 10.0 * 0.5 / 3.6 * 16.0 / wide * torch.exp(-r2 / 2 / wide)
        rise = out.temperature_c[i] - 37.0
        assert float((rise - want).abs().max()) < 0.01 * float(want.max())


def test_perfusion_holds_a_wide_heat_at_its_steady_state():
    """``Q / (w rho_b c_b)``, reached as ``1 - exp(-w rho_b c_b t / rho c)``."""
    maps, thermal = plain(perfusion=0.02)
    spot = th.Spot((0.0, 0.0, 0.0), (1e6, 1e6, 1e6), 0.02, (0.0, 1e4))
    out = th.heat(maps, [spot], [0.0, 30.0, 400.0], thermal=thermal, z_mm=[0.0])
    top, rate = 0.02e6 / (0.02 * th.BLOOD), 0.02 * th.BLOOD / 3.6e6
    middle = out.temperature_c[:, 32, 32] - 37.0
    want = torch.tensor([0.0, top * (1 - math.exp(-30 * rate)), top])
    torch.testing.assert_close(middle, want, atol=3e-3, rtol=0.0)


def test_dose_and_damage_of_a_known_temperature():
    maps, thermal = plain()
    spot = th.Spot((0.0, 0.0, 0.0), (1e6, 1e6, 1e6), 3.6 * 20.0 / 0.5, (0.0, 0.5))
    out = th.heat(maps, [spot], [0.5, 60.5], thermal=thermal, z_mm=[0.0], step_s=0.05)
    assert float(out.temperature_c[1].mean()) == pytest.approx(57.0, abs=1e-3)
    minutes = float((out.cem43[1] - out.cem43[0]).mean())
    assert minutes == pytest.approx(0.5 ** (43 - 57), rel=1e-3)
    rate = [th.RATE * math.exp(-th.ENERGY / 8.314 / k) for k in (330.15, 310.15)]
    omega = 60 * (rate[0] - rate[1])
    assert float((out.damage[1] - out.damage[0]).mean()) == pytest.approx(omega, rel=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_the_heat_of_a_needle_is_its_watts(device):
    needle = ab.Needle((0.0, 0.0, 0.0), (0.0, 40.0, 0.0), 30.0, (0.0, 1.0), active_mm=20.0)
    axis = torch.arange(-60, 60, 1.0, device=device, dtype=torch.float64) + 0.5
    where = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"))
    assert float(needle.power(where).sum()) * 1e-3 == pytest.approx(30.0, rel=0.01)


DRIFT = (0.0, 1.0, 2.0, 3.0)
NEEDLE = ab.Needle(
    (-70.0, 0.0, 0.0), (-170.0, 0.0, 0.0), 8.0, (10.0, 130.0), radius_mm=1.6, reach_mm=6.0
)
FOCUS = th.Spot((-90.0, 0.0, 0.0), (12.0, 12.0, 30.0), 0.7, (10.0, 130.0))


def thermometry(source, device="cpu"):
    maps = liver(device)
    maps = replace(maps, record={**maps.record, "slice_z_mm": 0.0})
    heating = th.heat(maps, [source], [0.0, 60.0, 130.0, 180.0])
    seq = sl.parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(384.0, 384.0), slice_mm=5.0, tr_ms=40.0,
                             te_ms=10.0, flip_deg=25.0, dummies=5)  # fmt: skip
    scanner = ScannerCondition(1.5, 4, coil_seed=1, snr0=60.0)
    seen = source.placed(maps) if source is NEEDLE else maps
    scan = ab.acquire_thermometry(seq, seen, scanner, heating, matrix=(N, N), noise_seed=1, drift_hz=DRIFT)  # fmt: skip
    return seen, heating, scan


def whole(maps):
    """The voxels that liver fills."""
    tissue = maps.labels == maps.label_names.index("liver")
    return torch.nn.functional.avg_pool2d(tissue[None, None].float(), 2)[0, 0] > 0.99


@pytest.mark.parametrize("device", DEVICES)
def test_thermometry_of_a_focus_within_a_degree(device):
    maps, _, scan = thermometry(FOCUS, device)
    cold = whole(maps) & (scan.change_c.abs().amax(0) < 0.05)
    got = ab.temperature_change(scan, unheated=cold, order=0)
    warm = whole(maps) & (scan.change_c[2] > 5)
    assert int(warm.sum()) >= 10
    error = (got - scan.change_c)[2][warm]
    assert float(error.abs().median()) < 1.0
    assert float(error.mean().abs()) < 0.7
    drifting = ab.temperature_change(scan)
    # 1 Hz of drift per image reads as -1 / (0.01 ppm f0) degrees.
    offset = float((drifting - got)[2][warm].mean())
    assert offset == pytest.approx(-2.0 / (0.01 * 42.577 * 1.5), rel=0.05)
    again = thermometry(FOCUS, device)[2]
    assert torch.equal(again.kspace, scan.kspace)


def test_a_needle_hides_what_it_heats_and_shows_what_lies_beside():
    maps, heating, scan = thermometry(NEEDLE)
    assert int((maps.labels == maps.label_names.index("metal")).sum()) > 0
    cold = whole(maps) & (scan.change_c.abs().amax(0) < 0.05)
    got = ab.temperature_change(scan, unheated=cold, order=0)
    warm = whole(maps) & (scan.change_c[2] > 2)
    error = (got - scan.change_c)[2][warm]
    assert int(warm.sum()) >= 8
    assert float(error.median().abs()) < 1.5
    assert float(heating.cem43[-1].max()) > 10


def test_heated_maps():
    maps = liver()
    maps = replace(maps, b0_hz=torch.full_like(maps.pd, 7.0))
    spot = th.Spot((0.0, 0.0, 0.0), (30.0, 30.0, 30.0), 1.0, (0.0, 60.0))
    heating = th.heat(maps, [spot], [0.0, 60.0], z_mm=[0.0])
    same = th.heated(maps, heating, 0)
    for name in ("pd", "t1_ms", "t2_ms", "b0_hz", "ppm"):
        torch.testing.assert_close(getattr(same, name), getattr(maps, name), rtol=1e-4, atol=0)
    hot = th.heated(maps, heating, 1)
    fat = maps.ppm < -1
    assert torch.equal(hot.b0_hz[fat], maps.b0_hz[fat])
    water = ~fat & (maps.pd > 0)
    rise = heating.temperature_c[1] - 37
    want = 7.0 - 0.01 * 42.577 * 1.5 * rise
    torch.testing.assert_close(hot.b0_hz[water], want[water], rtol=0, atol=1e-3)
    assert hot.record["heating"]["thermal"]["liver"]["status"] == "source"


def test_a_stack_conducts_through_its_slices():
    maps, thermal = plain()
    layers = [replace(maps, slice_mm=2.0, record={"slice_z_mm": 2.0 * i}) for i in range(5)]
    spot = th.Spot((0.0, 0.0, 4.0), (5.0, 5.0, 0.5), 10.0, (0.0, 2.0))
    out = th.heat(layers, [spot], [2.0, 60.0], thermal=thermal)
    total = (out.temperature_c - 37).sum((1, 2, 3))
    assert float(total[1]) == pytest.approx(float(total[0]), rel=1e-3)
    rise = out.temperature_c[1, :, 32, 32] - 37
    assert float(rise[2]) > float(rise[1]) > float(rise[0]) > 0
    assert float(rise[0]) == pytest.approx(float(rise[4]), rel=1e-4)
    assert len(th.heated(layers, out, 1)) == 5


def test_refusals():
    maps, _ = plain()
    spot = th.Spot((0.0, 0.0, 0.0), (5.0, 5.0, 5.0), 1.0, (0.0, 2.0))
    for make, match in (
        (lambda: th.heat(maps, [spot], [2.0, 1.0], z_mm=[0.0]), "must grow"),
        (lambda: th.heat(replace(maps, record={}), [spot], [1.0]), "give z_mm"),
        (lambda: th.heat(maps, [spot], [1.0], z_mm=[0.0], step_s=100.0), "step_s must be"),
        (lambda: th.heat(maps, [spot], [1.0], z_mm=[0.0], thermal={"cheese": QUIET}), "no tissue"),
        (
            lambda: th.heat(maps, [replace(spot, peak_w_ml=500.0)], [2.0], z_mm=[0.0]),
            "it boils at 100",
        ),
        (lambda: th.Spot((0.0, 0.0, 0.0), (0.0, 1.0, 1.0), 1.0, (0.0, 1.0)), "needs a size"),
        (lambda: ab.Needle((0.0, 0.0, 0.0), (0.0, 9.0, 0.0), 1.0, (0.0, 1.0)), "active_mm"),
    ):
        with pytest.raises(ValueError, match=match):
            make()


def test_boiling_between_two_kept_times_is_refused():
    """A short strong heating that has cooled by the only time that is kept."""
    burst = th.Spot((0.0, 0.0, 0.0), (4.0, 4.0, 20.0), 200.0, (0.0, 2.0))
    with pytest.raises(ValueError, match="it boils at 100"):
        th.heat(uniform("liver"), [burst], (600.0,), z_mm=[0.0])
