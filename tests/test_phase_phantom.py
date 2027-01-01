"""The closed-form field of balls and tubes, and the phantoms drawn with them."""

import math

import pytest
import torch
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.patient_susceptibility import susceptibility_field
from spectramr_io.phase_phantom import (
    AIR_OVER_WATER_PPM,
    Inclusion,
    draw_inclusions,
    inclusion_field,
    phase_phantom,
)
from spectramr_io.vial_phantom import Vial

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
GRID = {"matrix": (32, 32), "fov_mm": (200.0, 200.0), "slice_mm": 5.0}


def body(shape="ball", chi=1.0, at=(0.0, 0.0), radius=12.0):
    return Inclusion(Vial("v", at, radius, 900.0, 80.0), chi, shape)


@pytest.mark.parametrize("b0", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.6, 0.0, 0.8)])
@pytest.mark.parametrize("shape", ["ball", "tube"])
def test_the_field_is_that_of_the_dipole_convolution(shape, b0):
    n, h = 96, 1.5
    x = (torch.arange(n) - n // 2) * h
    z, y, x = torch.meshgrid(x, x, x, indexing="ij")
    r2 = x * x + y * y + (z * z if shape == "ball" else 0)
    want = susceptibility_field((r2 <= 144.0).float(), (h, h, h), b0)[n // 2]
    got = inclusion_field(torch.stack([x, y, z])[:, n // 2], [body(shape)], b0).float()
    # Away from the surface, whose cells the convolution only has whole, and from the edge, which is periodic.
    r = r2[n // 2].sqrt()
    far = (r < 8.0) | ((r > 17.0) & (r < 40.0))
    assert float((got - want)[far].abs().max()) < 0.03
    assert float(got.abs().max()) > 0.1


def test_fields_add_up_and_a_ball_is_empty_of_its_own():
    where = torch.zeros(3, 1, 3, dtype=torch.float64)
    where[0, 0] = torch.tensor([0.0, 24.0, 48.0])
    two = [body(), body("tube", -0.5, (0.0, 48.0))]
    alone = [inclusion_field(where, [b]) for b in two]
    torch.testing.assert_close(inclusion_field(where, two), sum(alone))
    assert alone[0][0].tolist() == pytest.approx([0.0, -1.0 / 3.0 / 8.0, -1.0 / 3.0 / 64.0])
    assert alone[1][0].tolist() == pytest.approx([0.0, 0.0, -0.5 / 3.0])


@pytest.mark.parametrize("device", DEVICES)
def test_a_phantom_holds_the_same_ppm_at_every_field(device):
    bath, held = draw_inclusions(5, fov_mm=GRID["fov_mm"], air_share=1.0)
    low, high = (phase_phantom(bath, held, field_t=f, device=device, **GRID) for f in (0.3, 3.0))
    assert low.pd.device.type == device and low.b0_hz.any()
    torch.testing.assert_close(high.b0_hz, 10.0 * low.b0_hz)
    top = AIR_OVER_WATER_PPM / 3.0 * GAMMA_MHZ_T * 3.0
    assert 0.3 * top < float(high.b0_hz.abs().max()) <= 1.5 * top
    assert not high.pd[high.labels == high.label_names.index("air")].any()


def test_drawn_inclusions_follow_the_seed_lie_in_the_bath_and_do_not_touch():
    for seed in range(30):
        bath, held = draw_inclusions(seed, fov_mm=GRID["fov_mm"])
        assert (bath, held) == draw_inclusions(seed, fov_mm=GRID["fov_mm"])
        assert held
        vials = [i.vial for i in held]
        for i, v in enumerate(vials):
            assert math.dist(v.centre_mm, bath.centre_mm) + v.radius_mm < bath.radius_mm
            assert all(
                math.dist(v.centre_mm, o.centre_mm) > v.radius_mm + o.radius_mm for o in vials[:i]
            )
    assert draw_inclusions(1, fov_mm=GRID["fov_mm"]) != draw_inclusions(2, fov_mm=GRID["fov_mm"])


def test_what_makes_no_phantom_is_refused():
    with pytest.raises(ValueError, match="'ball' or 'tube'"):
        body("cube")
    with pytest.raises(ValueError, match="chi_ppm must be finite"):
        body(chi=math.inf)
    with pytest.raises(ValueError, match="a direction"):
        inclusion_field(torch.zeros(3, 2), [body()], (0.0, 0.0, 0.0))
    for bad in ({"count": (5, 2)}, {"radius_mm": (-1.0, 3.0)}, {"air_share": 2.0}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            draw_inclusions(0, fov_mm=(200.0, 200.0), **bad)
