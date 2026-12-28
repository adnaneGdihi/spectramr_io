"""A phantom of vials: its maps are the values given, and a scan of it follows the signal equation."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from _measured_helpers import FOV, N, replay, spin_echo
from spectramr_io.scanner_fields import positions
from spectramr_io.vial_phantom import Vial, disc_labels, vial_phantom

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
BATH = Vial("bath", (0.0, 0.0), 90.0, 2000.0, 1500.0)
ONE = Vial("one", (-40.0, 0.0), 24.0, 400.0, 60.0, pd=0.8)
TWO = Vial("two", (40.0, 10.0), 24.0, 900.0, 120.0)
KW: dict[str, Any] = {"matrix": (N, N), "fov_mm": FOV, "slice_mm": 5.0, "field_t": 0.05}


def test_labels_hold_the_area_and_place_of_a_disc():
    lab = disc_labels([(30.0, -20.0)], 25.0, matrix=(N, N), fov_mm=FOV, oversample=8)
    cell = (FOV[0] / lab.shape[0]) * (FOV[1] / lab.shape[1])
    assert float((lab == 1).sum()) * cell == pytest.approx(math.pi * 25.0**2, rel=0.01)
    y, x = torch.nonzero(lab == 1).double().mean(0).tolist()
    middle = N // 2 * 8 + 3.5  # the isocentre is the middle of pixel N // 2
    assert (y - middle) * FOV[0] / lab.shape[0] == pytest.approx(30.0, abs=1.0)
    assert (x - middle) * FOV[1] / lab.shape[1] == pytest.approx(-20.0, abs=1.0)


def test_discs_over_and_beyond_the_edge_match_the_whole_grid():
    centres, radii = [(0.0, 0.0), (-FOV[0] / 2, 3.0), (7.0, 2 * FOV[1])], [20.0, 15.0, 9.0]
    lab = disc_labels(centres, radii, matrix=(N, N), fov_mm=FOV, oversample=3)
    x, y, _ = positions((3 * N, 3 * N), (N, N), FOV)
    whole = torch.zeros_like(lab)
    for k, ((cy, cx), r) in enumerate(zip(centres, radii, strict=True), start=1):
        whole[(y - cy) ** 2 + (x - cx) ** 2 <= r * r] = k
    assert torch.equal(lab, whole) and set(lab.unique().tolist()) == {0, 1, 2}


def test_a_later_vial_covers_an_earlier_one_and_the_maps_hold_its_values():
    maps = vial_phantom([BATH, ONE, TWO], **KW)
    assert maps.label_names == ("background", "bath", "one", "two")
    for k, v in enumerate((BATH, ONE, TWO), start=1):
        inside = maps.labels == k
        assert bool(inside.any())
        assert torch.all(maps.t1_ms[inside] == v.t1_ms) and torch.all(maps.t2_ms[inside] == v.t2_ms)
        assert torch.allclose(maps.pd[inside], torch.tensor(v.pd))
    assert float(maps.pd[maps.labels == 0].abs().max()) == 0.0
    assert not maps.adc_known
    known = vial_phantom([Vial("bath", (0.0, 0.0), 90.0, 2e3, 1e3, adc=2e-3)], **KW)
    assert known.adc_known and float(known.adc.max()) == pytest.approx(2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_a_spin_echo_of_the_phantom_follows_the_signal_equation(device):
    maps = vial_phantom([BATH, ONE, TWO], device=device, **KW)
    image = replay(spin_echo(800.0, 30.0), maps, 0.05).abs()
    core = disc_labels(
        [ONE.centre_mm, TWO.centre_mm], 10.0, matrix=(N, N), fov_mm=FOV, device=device
    )

    def signal(v: Vial) -> float:
        # Spin echo of 90 and 180 degrees: the 180 at TE/2 turns the recovery round.
        e = math.exp(-800.0 / v.t1_ms)
        half = math.exp(-(800.0 - 15.0) / v.t1_ms)
        return v.pd * (1.0 - 2.0 * half + e) * math.exp(-30.0 / v.t2_ms)

    got = float(image[core == 1].mean() / image[core == 2].mean())
    assert got == pytest.approx(signal(ONE) / signal(TWO), rel=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_draws_the_same_phantom():
    a, b = (vial_phantom([BATH, ONE, TWO], device=d, **KW) for d in ("cpu", "cuda"))
    for name in ("labels", "t1_ms", "t2_ms", "pd"):
        assert torch.equal(getattr(a, name), getattr(b, name).cpu())


@pytest.mark.parametrize(
    ("change", "match"),
    [({"t1_ms": 0.0}, "t1_ms"), ({"pd": -1.0}, "pd"), ({"adc": float("nan")}, "adc")],
)
def test_a_vial_refuses_values_by_name(change, match):
    with pytest.raises(ValueError, match=match):
        Vial(
            **{"name": "v", "centre_mm": (0.0, 0.0), "radius_mm": 5.0, "t1_ms": 1.0, "t2_ms": 1.0}
            | change
        )


def test_the_phantom_refuses_double_names_and_empty_lists():
    with pytest.raises(ValueError, match="twice"):
        vial_phantom([BATH, BATH], **KW)
    with pytest.raises(ValueError, match="centres"):
        vial_phantom([], **KW)
    with pytest.raises(ValueError, match="oversample"):
        vial_phantom([BATH], oversample=0, **KW)
