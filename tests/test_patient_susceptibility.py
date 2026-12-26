"""The field of gas against closed forms: a ball and a cylinder, inside and out."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_susceptibility as ps
from spectramr_io.patient_twin import PatientSpec, render_patient

N, RADIUS, CHI = 96, 10.0, 9.0


def grid():
    axis = torch.arange(N, dtype=torch.float32) - N // 2
    return torch.meshgrid(axis, axis, axis, indexing="ij")


def inside(r2):
    """Smooth to a cell: a hard edge rings."""
    return CHI * torch.clamp(RADIUS + 0.5 - r2.sqrt(), 0, 1)


def test_a_ball_has_no_field_inside_and_a_dipole_outside():
    z, y, x = grid()
    r = (x**2 + y**2 + z**2).sqrt()
    chi = inside(r**2)
    got = ps.susceptibility_field(chi, (1.0, 1.0, 1.0), (0, 0, 1))
    assert float(got.mean()) == pytest.approx(0.0, abs=1e-4)
    assert float(got[r < 7].abs().max()) < 0.03 * CHI
    want = CHI / 3 * (RADIUS / r) ** 3 * (3 * z**2 / r**2 - 1)
    shell = (r > 13) & (r < 24)
    assert float((got - want)[shell].abs().max()) < 0.05 * float(want[shell].abs().max())


@pytest.mark.parametrize(
    ("b0", "core", "side"),
    [((0, 0, 1), 1 / 3, 0.0), ((0, 1, 0), -1 / 6, 0.5), ((0, 1, 1), 1 / 12, 0.25)],
)
def test_a_cylinder_depends_on_its_angle_to_the_field(b0, core, side):
    _, y, x = grid()
    r = (x**2 + y**2).sqrt()
    chi = inside(r**2)
    got = ps.susceptibility_field(chi, (1.0, 1.0, 1.0), b0)[0]
    # The removed mean is that of the kernel's core over the filled share of the box.
    got = got + (core * chi[0].mean())
    r, x, y = r[0], x[0], y[0]
    assert float(got[r < 7].mean()) == pytest.approx(core * CHI, abs=0.03 * CHI)
    want = side * CHI * (RADIUS / r) ** 2 * (y**2 - x**2) / r**2
    shell = (r > 13) & (r < 20)
    assert float((got - want)[shell].abs().max()) < 0.06 * CHI * max(side, 0.25)


@pytest.mark.parametrize(("anatomy", "gas"), [("prostate", "gas"), ("heart", "lung")])
def test_a_patient_s_field_is_strongest_at_the_gas_and_linear_in_b0(anatomy, gas):
    args = {"matrix": 128, "fov_mm": 400.0}
    spec = PatientSpec(anatomy, "healthy", 2)
    maps = render_patient(spec, field_t=3.0, **args)
    b0 = ps.patient_b0(spec, field_t=3.0, **args)
    assert b0.shape == maps.pd.shape and b0.dtype == torch.float32 and b0.isfinite().all()
    names = maps.label_names
    void = (maps.labels == names.index(gas)).float()[None, None]
    near = torch.nn.functional.max_pool2d(void, 9, 1, 4)[0, 0].bool() & (void[0, 0] == 0)
    body = (maps.pd > 0) & (void[0, 0] == 0)
    rms = [float(b0[m].square().mean().sqrt()) for m in (near & body, body & ~near)]
    assert rms[0] > 1.3 * rms[1], rms
    assert 20 < float(b0[body].abs().max()) < 1500
    half = ps.patient_b0(spec, field_t=1.5, **args)
    assert torch.allclose(half * 2, b0, atol=0.05 * float(b0.abs().max()))


def test_a_shim_takes_its_polynomial_out():
    args = {"matrix": 64, "fov_mm": 400.0, "field_t": 3.0}
    spec = PatientSpec("prostate", "healthy", 2)
    body = render_patient(spec, **args).pd > 0
    rms = [
        float(ps.patient_b0(spec, shim=k, **args)[body].square().mean().sqrt()) for k in range(3)
    ]
    assert rms[0] > rms[1] * 0.999 > rms[2] * 0.998


def test_refusals():
    with pytest.raises(ValueError, match="direction"):
        ps.susceptibility_field(torch.zeros(4, 4, 4), (1, 1, 1), (0, 0, 0))
    with pytest.raises(ValueError, match="shim"):
        ps.patient_b0(PatientSpec("heart", "healthy", 0), matrix=32, fov_mm=400, field_t=3, shim=3)


def test_the_field_of_a_volume_holds_that_of_its_slice():
    args = {"matrix": 32, "fov_mm": 400.0, "field_t": 3.0}
    spec = PatientSpec("prostate", "healthy", 2)
    one = ps.patient_b0(spec, **args)
    alone = ps.volume_b0(spec, slices=1, slice_mm=4.0, **args)
    assert torch.allclose(alone[0], one, atol=1e-3)
    slab = ps.volume_b0(spec, slices=8, slice_mm=4.0, **args)
    assert slab.shape == (8, 64, 64) and slab.dtype == torch.float32
    # The shims differ, by a smooth field far below that of the gas.
    assert float((slab[4] - one).std()) < 0.1 * float(one.std())
    assert float((slab[0] - slab[7]).std()) > 1.0, "Hz"
    with pytest.raises(ValueError, match="leave the"):
        ps.volume_b0(spec, slices=100, slice_mm=10.0, **args)
