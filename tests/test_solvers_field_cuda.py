"""CUDA against host for the field-map methods: every output of two different items with their own
masks (and weights, where taken), relative to the host's peak."""

import pytest

torch = pytest.importorskip("torch")
from _field_problems import complex_of, spheres
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
VOXEL = {"voxel_z": 2.0, "voxel_y": 1.0, "voxel_x": 1.0}
TILT = {"b0_z": 0.8660254, "b0_y": 0.5}
DIPOLE = VOXEL | TILT


def real(chi):
    return complex_of(chi)


def phasor(chi):
    return torch.exp(30j * chi).to(torch.complex64)


#: name -> (data of a susceptibility, takes weights, parameters)
CASES = {
    "qsm_tkd": (real, False, DIPOLE),
    "qsm_l2": (real, False, DIPOLE | {"beta": 0.02}),
    "unwrap_ls": (phasor, False, {"congruent": True}),
    "unwrap_ls_3d": (phasor, False, {"rhs": "laplacian"}),
    "pc_unwrap": (real, False, {"venc": 0.15}),
    "pdf": (real, True, DIPOLE),
    "vsharp": (real, False, VOXEL | {"radii": [6, 4, 2]}),
    "pc_background": (real, True, {"order": 2}),
    "pc_background_3d": (real, True, {"order": 2}),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("shape", [(32, 40, 36), (17, 25, 31)])
def test_a_method_agrees_with_the_host(name, shape):
    make, weighted, kw = CASES[name]
    (chi, mask), (other, _) = spheres(shape), spheres(shape, seed=5)
    data = torch.stack([make(chi), make(1.7 * other)])
    if not solvers.solver_meta(name)["coupled"]:
        # Every slice is an item here, and the outer ones of the phantom have an empty mask.
        middle = slice(shape[0] // 2 - 4, shape[0] // 2 + 4)
        data, mask = data[:, middle], mask[middle]
    smaller = mask.clone()
    smaller[..., : shape[2] // 3] = 0
    arrays = {"mask": torch.stack([mask, smaller])}
    if weighted:
        g = torch.Generator().manual_seed(1)
        arrays["weights"] = 0.1 + torch.rand(2, *mask.shape, generator=g)
    host = solvers.solve(name, data, **arrays, **kw)
    on_device = {k: v.cuda() for k, v in arrays.items()}
    dev = solvers.solve(name, data.cuda(), **on_device, **kw)
    assert dev.info["backend"] == "cuda"
    for out, want in host.outputs.items():
        got = dev.outputs[out]
        assert got.is_cuda
        err = float((got.cpu() - want).abs().max() / want.abs().max().clamp(min=1.0e-30))
        print(f"{name} {shape} {out}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= 5e-5, out
    assert dev.status() == host.status()
    assert torch.equal(dev.info["iterations"].cpu(), host.info["iterations"])
    for key, rtol in (("data_residual", 1e-4), ("objective", 1e-4), ("residual", 1e-2)):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=rtol, atol=1e-9, equal_nan=True), key
    again = solvers.solve(name, data.cuda(), **on_device, **kw)
    for out in host.outputs:
        assert torch.equal(again.outputs[out], dev.outputs[out]), out


def test_pdf_run_long_has_the_error_of_the_host_not_its_map():
    # At 50 steps float32 CG has lost orthogonality and the maps differ by percents on either
    # device, so the devices are compared by their error against the known local field.
    (chi, mask), shape = spheres((48, 56, 52)), (48, 56, 52)
    k = torch.meshgrid(*[torch.fft.fftfreq(n, dtype=torch.float64) for n in shape], indexing="ij")
    k2 = sum(q * q for q in k)
    k2[0, 0, 0] = 1
    d = 1 / 3 - k[0] ** 2 / k2
    d[0, 0, 0] = 0
    forward = lambda x: torch.fft.ifftn(d * torch.fft.fftn(x.double())).real  # noqa: E731
    source = torch.zeros(shape)
    source[:4, 20:36, 20:32] = 5.0
    local = (forward(chi) * mask).float()
    total = complex_of(local + (forward(source * (1 - mask)) * mask).float())
    kw = {"voxel_z": 1.0, "voxel_y": 1.0, "voxel_x": 1.0, "tol": 1e-3, "max_iter": 50}
    errors = []
    for data, m in ((total, mask), (total.cuda(), mask.cuda())):
        out = solvers.solve("pdf", data, mask=m, **kw).outputs["local_field"].cpu()
        errors.append(float((out - local)[mask > 0].norm() / local[mask > 0].norm()))
    print(f"pdf, 50 steps, error against the truth: host {errors[0]:.3f}, cuda {errors[1]:.3f}")
    assert max(errors) < 0.5 and abs(errors[0] - errors[1]) < 0.01


def test_a_plane_with_an_empty_mask_is_no_signal_on_the_device():
    chi, mask = spheres()
    mask[[0, -1]] = 0
    data = phasor(chi)
    host = solvers.solve("unwrap_ls", data, mask=mask)
    dev = solvers.solve("unwrap_ls", data.cuda(), mask=mask.cuda())
    assert dev.status() == host.status()
    for out, want in host.outputs.items():
        got = dev.outputs[out].cpu()
        assert torch.allclose(got, want, atol=5e-5 * float(want.abs().max()), rtol=0), out
    # The mask of pc_background is the static tissue: a plane without it is refused.
    with pytest.raises(ValueError, match="has no sample"):
        solvers.solve("pc_background", real(chi).cuda(), mask=mask.cuda(), order=2)
