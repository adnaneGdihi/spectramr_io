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
    if name in ("unwrap_ls", "pc_background"):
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
    # CG accumulates float32 differences over its iterations.
    bound = 5e-4 if name == "pdf" else 5e-5
    for out, want in host.outputs.items():
        got = dev.outputs[out]
        assert got.is_cuda
        err = float((got.cpu() - want).abs().max() / want.abs().max().clamp(min=1.0e-30))
        print(f"{name} {shape} {out}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= bound, out
    assert dev.status() == host.status()
    assert torch.equal(dev.info["iterations"].cpu(), host.info["iterations"])
    for key, rtol in (("data_residual", 1e-4), ("objective", 1e-4), ("residual", 1e-2)):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=rtol, atol=1e-9, equal_nan=True), key
    again = solvers.solve(name, data.cuda(), **on_device, **kw)
    for out in host.outputs:
        assert torch.equal(again.outputs[out], dev.outputs[out]), out
