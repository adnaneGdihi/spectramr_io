"""The solver space on CUDA against the host: single reductions, the fused normal operator, the
workspace, and what a call refuses or reports as ``no_signal``. The methods themselves are held in
``test_solvers_cuda.py``."""

import pytest

torch = pytest.importorskip("torch")
from _solver_problems import (
    CALIBRATED,
    call_of,
    line_mask,
    on_cuda,
    rel,
    required_options,
    sense_methods,
    synthetic,
)
from spectramr_io import _native, gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
#: ``dlmri`` needs noisy data for a determined answer: ``test_solvers_sparsity_cuda.py``.
RECON = [n for n in sense_methods(solvers) if n != "dlmri"]


def reductions(kind, vectors, dims):
    """The reduction of ``vectors`` on the host at two thread counts and on the device."""
    host = _native.solver_reduce(kind, [v.numpy() for v in vectors], dims, 1)
    assert host == _native.solver_reduce(kind, [v.numpy() for v in vectors], dims, 8)
    dev = [v.cuda() for v in vectors]
    out = torch.zeros(dims[0], dtype=torch.float64, device="cuda")
    frame = (0, torch.cuda.current_stream().cuda_stream)
    args = (frame, kind, [(v.data_ptr(), v.numel()) for v in dev], dims, out.data_ptr())
    size = _native.gpu_solver_reduce(*args)
    work = torch.empty(size + 256, dtype=torch.uint8, device="cuda")
    at = -work.data_ptr() % 256
    _native.gpu_solver_reduce(*args, (work.data_ptr() + at, size))
    return torch.tensor(host, dtype=torch.float64), out.cpu()


@pytest.mark.parametrize("dims", [(3, 1, 5, 61, 47), (2, 2, 4, 256, 256), (1, 1, 16, 640, 512)])
@pytest.mark.skipif(not hasattr(_native, "solver_reduce"), reason="needs a --features parity wheel")
def test_a_reduction_agrees_with_the_host(dims):
    """Each reduction on its own, to 1e-12 of the sum of its terms' magnitudes: float64 sums of the
    same products in another order."""
    gpu.init()
    g = torch.Generator().manual_seed(1)
    a, b, c, d = (torch.randn(dims, dtype=torch.complex64, generator=g) for _ in range(4))
    a[-1] *= 1e6  # items of very different size
    size = lambda x: x.abs().double().square().flatten(1).sum(1).sqrt()  # noqa: E731
    n1 = a.abs().double().flatten(1).sum(1)
    for kind, v, scale in (
        ("dot", (a, b), size(a) * size(b)),
        ("dot", (a, a), size(a) ** 2),
        ("diff", (a, b, c, d), size(a - b) * size(c - d)),
        ("one", (a,), n1),
        ("peak", (a,), n1 / a[0].numel()),
        ("power", (a,), size(a) ** 2 / a[0, 0, 0].numel()),
    ):
        host, dev = reductions(kind, v, dims)
        err = ((host - dev).abs() / scale).max()
        print(f"{kind} {dims}: {err:.1e}")
        assert host.all() and err <= 1e-12


@pytest.mark.parametrize("sets", [1, 2])
@pytest.mark.parametrize(
    "plane",
    [
        (320, 320),
        (256, 256),
        (224, 240),
        (400, 448),
        (192, 640),
        (20, 42),
        (15, 512),
        (96, 368),
        (11, 9),
    ],
)
@pytest.mark.skipif(not hasattr(_native, "solver_normal"), reason="needs a --features parity wheel")
def test_the_fused_normal_operator_is_its_parts_on_the_host_and_the_device(plane, sets):
    """Three items, weights alike along the rows, along the columns and neither, so every fused form
    runs, 368 = 16 * 23 and 11 the unfused one. Each item against the host's sequence of parts."""
    gpu.init()
    (h, w), coils = plane, 5
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, sets, h, w, dtype=torch.complex64, generator=g)
    maps = torch.randn(3, sets, coils, h, w, dtype=torch.complex64, generator=g)
    line, full = torch.rand(1, w, generator=g), torch.rand(h, w, generator=g)
    weights = torch.stack([line.expand(h, w), torch.rand(h, 1, generator=g).expand(h, w), full])
    dims = (3, sets, coils, h, w)
    host = [a.contiguous().numpy() for a in (maps, weights, x)]
    want = torch.from_numpy(_native.solver_normal(False, dims, *host, 8)).view(3, -1)
    dev = [torch.from_numpy(a).cuda() for a in host]
    frame = (0, torch.cuda.current_stream().cuda_stream)

    def device(fused, dev, dims):
        out = torch.full_like(dev[2], float("nan"))
        args = (frame, fused, dims, [t.data_ptr() for t in (*dev, out)])
        size = _native.gpu_solver_normal(*args)
        work = torch.empty(size + 256, dtype=torch.uint8, device="cuda")
        at = -work.data_ptr() % 256
        _native.gpu_solver_normal(*args, (work.data_ptr() + at, size))
        return out.flatten(1).cpu()

    def off(a):
        return ((a - want).norm(dim=1) / want.norm(dim=1)).max().item()

    fused = device(True, dev, dims)
    found = {
        "host fused": torch.from_numpy(_native.solver_normal(True, dims, *host, 8)).view(3, -1),
        "device parts": device(False, dev, dims),
        "device fused": fused,
    }
    print(plane, sets, {k: f"{off(v):.1e}" for k, v in found.items()})
    assert all(off(v) < 1e-6 for v in found.values())
    for i in range(3):
        one = [t[i : i + 1].contiguous() for t in dev]
        assert torch.equal(device(True, one, (1, *dims[1:]))[0], fused[i]), f"item {i} alone"


def test_the_workspace_goes_back_to_torch():
    k, maps = synthetic(items=2)
    k, maps, mask = k.cuda(), maps.cuda(), line_mask(48, 2, 8).cuda()
    solvers.solve("cg_sense", k, mask=mask, maps=maps, max_iter=2)
    before = torch.cuda.memory_allocated()
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps, max_iter=400, tol=0.0)
    image = r.image.numel() * 8 + r.info["status"].numel() * 8 * 16
    assert torch.cuda.memory_allocated() - before <= image + 4096  # the workspace is returned


def test_a_cuda_call_refuses_host_threads_nan_and_mixed_devices():
    k, maps = synthetic()
    mask = line_mask(48, 2, 8)
    with pytest.raises(ValueError, match="threads"):
        solvers.solve("cg_sense", k.cuda(), mask=mask.cuda(), maps=maps.cuda(), threads=2)
    with pytest.raises(ValueError, match="mixes devices"):
        solvers.solve("cg_sense", k.cuda(), mask=mask, maps=maps.cuda())
    k[1, 2, 3, 4] = float("inf")
    with pytest.raises(ValueError, match="kspace holds a NaN"):
        solvers.solve("cg_sense", k.cuda(), mask=mask.cuda(), maps=maps.cuda())


@pytest.mark.parametrize("name", [*RECON, *CALIBRATED])
def test_cuda_reports_no_signal_and_an_empty_mask_as_the_host_does(name):
    k, maps = synthetic(items=3)
    k, maps = k.clone(), maps.clone()
    k[0], maps[1] = 0, 0
    meta = solvers.solver_meta(name)
    kw = required_options(name)
    if "x_init" in meta["optional"]:
        kw["x_init"] = torch.ones(3, 64, 48, dtype=torch.complex64)
    data, given = call_of(solvers, name, k, line_mask(48, 2, 8), maps, **kw)
    host = solvers.solve(name, data, **given)
    dev = solvers.solve(name, data.cuda(), **on_cuda(given))
    assert dev.status() == host.status()
    # A method that reads no maps has a signal in the item whose maps are 0.
    dead = 2 if "maps" in given else 1
    image = dev.outputs["kspace" if "kspace" in dev.outputs else "image"]
    assert dev.status()[:dead] == ["no_signal"] * dead and "no_signal" not in dev.status()[dead:]
    assert not image[:dead].any() and image[dead:].any()
    empty = torch.ones(3, 64, 48)
    empty[1] = 0
    data, given = call_of(solvers, name, k, empty, maps, **kw)
    with pytest.raises(ValueError, match="item 1 has no sample"):
        solvers.solve(name, data.cuda(), **on_cuda(given))


@pytest.mark.parametrize("name", ["homodyne", "pocs_pf"])
def test_cuda_reports_no_signal_of_a_partial_fourier_item_as_the_host_does(name):
    k, _ = synthetic(items=2)
    k = k.clone()
    k[0] = 0
    mask = (torch.arange(48) >= 16).float().expand(64, 48)
    host = solvers.solve(name, k, mask=mask, **required_options(name))
    dev = solvers.solve(name, k.cuda(), mask=mask.cuda(), **required_options(name))
    assert dev.status() == host.status()
    assert dev.status()[0] == "no_signal" and dev.status()[1] != "no_signal"


@pytest.mark.parametrize("name", ["homodyne", "pocs_pf"])
def test_cuda_keeps_a_weak_coil_beside_a_strong_one_as_the_host_does(name):
    k, _ = synthetic(items=1, coils=1)
    k = k[:1, :1]
    two = torch.cat([k, k * 1e-5j], 1)
    mask = (torch.arange(48) >= 16).float().expand(64, 48)
    host = solvers.solve(name, two, mask=mask, **required_options(name))
    dev = solvers.solve(name, two.cuda(), mask=mask.cuda(), **required_options(name))
    a, b = (r.outputs["coil_images"][:, 1].cpu() for r in (dev, host))
    assert b.abs().max() > 0
    assert rel(a, b) < 5e-5
