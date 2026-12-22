"""CUDA against host for the field-map methods (``precision_table.rs``): 5e-5 of the host's peak, 5e-4 for CG."""

import pytest

torch = pytest.importorskip("torch")
from _field_problems import complex_of, spheres
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
VOXEL = {"voxel_z": 2.0, "voxel_y": 1.0, "voxel_x": 1.0}

def real(chi):
    return complex_of(chi)


def phasor(chi):
    return torch.exp(30j * chi).to(torch.complex64)


#: name -> (output, data of a susceptibility, parameters)
CASES = {
    "qsm_tkd": ("chi", real, VOXEL),
    "qsm_l2": ("chi", real, VOXEL | {"beta": 0.02}),
    "unwrap_ls": ("phase", phasor, {"congruent": True}),
    "unwrap_ls_3d": ("phase", phasor, {"rhs": "laplacian"}),
    "pc_unwrap": ("velocity", real, {"venc": 0.15}),
    "pdf": ("local_field", real, VOXEL),
    "vsharp": ("local_field", real, {"radii": [5, 3, 1]}),
    "pc_background": ("corrected", real, {"order": 2}),
    "pc_background_3d": ("corrected", real, {"order": 2}),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("shape", [(32, 40, 36), (17, 25, 31)])
def test_a_method_agrees_with_the_host(name, shape):
    # CG accumulates float32 differences over its iterations.
    bound = 5e-4 if name == "pdf" else 5e-5
    out, make, kw = CASES[name]
    chi, mask = spheres(shape)
    data = torch.stack([make(chi), make(2 * chi)])
    host = solvers.solve(name, data, mask=mask, **kw)
    dev = solvers.solve(name, data.cuda(), mask=mask.cuda(), **kw)
    assert dev.outputs[out].is_cuda and dev.info["backend"] == "cuda"
    err = float((dev.outputs[out].cpu() - host.outputs[out]).abs().max() / host.outputs[out].abs().max())
    print(f"{name} {shape}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= bound
    assert dev.status() == host.status()
    for key in ("data_residual", "objective"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-9, equal_nan=True), key
    again = solvers.solve(name, data.cuda(), mask=mask.cuda(), **kw)
    assert torch.equal(again.outputs[out], dev.outputs[out])
