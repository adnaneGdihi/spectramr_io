"""The six methods of ``test_solvers_lowrank3`` across batches, thread counts, devices and items
they cannot solve."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import line_mask
from spectramr_io import gpu, solvers
from test_solvers_lowrank3 import DEVICES, coils_kspace, fid, series, t


@pytest.mark.parametrize("device", DEVICES)
def test_an_item_does_not_depend_on_its_batch(device):
    y = np.stack([coils_kspace(3, seed=s)[0] for s in (1, 2)]).astype(np.complex64)
    y[1] *= 1e6
    mask = line_mask(16, 2, 4, seed=2).expand(20, 16).to(device)
    kw = {"mask": mask, "rank": 14, "kernel": 3, "max_iter": 12}
    both = solvers.solve("loraks", t(y).to(device), **kw)
    for i in range(2):
        alone = solvers.solve("loraks", t(y[i : i + 1]).to(device), **kw)
        assert torch.equal(both.outputs["kspace"][i], alone.outputs["kspace"][0])


@pytest.mark.parametrize(
    "method,shape,kw,match",
    [
        ("cadzow", (1, 8, 8), {"rank": 2}, "signals are"),
        ("hsvd", (1, 1, 10), {"rank": 3, "dt": 1e-3}, "samples"),
        ("hsvd", (1, 1, 40), {"rank": 3, "dt": 1e-3, "remove_low": 0.0}, "together"),
        ("clear", (1, 8, 8), {"lam": 0.1, "shift": "fixed"}, "coils"),
    ],
)
def test_refusals(method, shape, kw, match):
    y = torch.ones(shape, dtype=torch.complex64)
    if method == "clear":
        kw = {**kw, "mask": torch.ones(shape[-2:])}
    with pytest.raises(ValueError, match=match):
        solvers.solve(method, y, **kw)


def problems(method):
    """A batch of two items of ``method``, large enough for several threads."""
    if method in ("loraks", "clear"):
        y = t(np.stack([coils_kspace(4, 48, 40, seed=s)[0] for s in (1, 2)]))
        mask = line_mask(40, 2, 8, seed=2).expand(48, 40)
        if method == "clear":
            return y, {"mask": mask, "lam": 0.01, "shift": "fixed", "max_iter": 8, "tol": 0.0}
        return y, {"mask": mask, "rank": 30, "kernel": 4, "max_iter": 6}
    if method == "mussels":
        k, maps = coils_kspace(4, 40, 40, seed=3)
        maps = maps / np.sqrt((np.abs(maps) ** 2).sum(0))
        masks = torch.stack([line_mask(40, 2, 8, seed=s).expand(40, 40) for s in range(2)])
        y = t(np.stack([np.stack([k, k]), np.stack([k, 2 * k])]))
        return y, {"mask": masks, "maps": t(maps), "rank": 20, "kernel": 4, "max_iter": 6}
    if method == "cadzow":
        y = np.stack([fid(256, noise=0.02, seed=s)[0] for s in range(4)]).reshape(2, 2, 1, 256)
        return t(y), {"rank": 3, "max_iter": 6}
    if method == "hsvd":
        y = np.stack([fid(256, noise=0.01, seed=s)[0] for s in range(8)])[:, None, None]
        return t(y), {"rank": 3, "dt": 5e-4}
    return t(np.stack([series(e=12, h=30, w=20, seed=s)[0] for s in (1, 7)])), {"block": 4}


METHODS = ["loraks", "clear", "mussels", "cadzow", "hsvd", "mppca"]


@pytest.mark.parametrize("method", METHODS)
def test_the_thread_count_does_not_change_an_output(method):
    y, kw = problems(method)
    one, many = (solvers.solve(method, y, threads=n, **kw) for n in (1, 8))
    for key, value in one.outputs.items():
        assert torch.equal(value, many.outputs[key]), key


@pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
@pytest.mark.parametrize("method", METHODS)
def test_cuda_agrees_with_the_host(method):
    """The bound of the rows ``solver:loraks``, ``solver:clear``, ``solver:mussels``,
    ``solver:cadzow``, ``solver:hsvd`` and ``solver:mppca`` of ``precision_table.rs``."""
    y, kw = problems(method)
    host = solvers.solve(method, y, **kw)
    moved = {k: v.cuda() if torch.is_tensor(v) else v for k, v in kw.items()}
    dev = solvers.solve(method, y.cuda(), **moved)
    for key, want in host.outputs.items():
        err = (dev.outputs[key].cpu() - want).abs().max() / want.abs().max()
        print(f"{method} {key}: max |cuda - cpu| / peak = {err:.2e}")
        assert err <= 1e-4, key
    assert dev.status() == host.status()


@pytest.mark.parametrize("device", DEVICES)
def test_an_item_without_a_fit_does_not_fail_the_batch(device):
    good = fid(256, noise=0.01)[0]
    delta = np.zeros(256, complex)
    delta[0] = 1
    y = t(np.stack([good, np.zeros(256, complex), delta])[:, None, None]).to(device)
    kw = {"rank": 3, "dt": 5e-4, "remove_low": -20.0, "remove_high": 60.0}
    r = solvers.solve("hsvd", y, **kw)
    alone = solvers.solve("hsvd", y[:1], **kw)
    for key, value in alone.outputs.items():
        assert torch.equal(r.outputs[key][:1], value), key
    status = r.status()
    assert status[0] == "converged" and status[1] == "no_signal"
    nan = r.outputs["frequencies_hz"][2].isnan().any().item()
    assert status[2] == ("nonfinite" if nan else "converged")


@pytest.mark.parametrize("device", DEVICES)
def test_mppca_gives_an_empty_patch_rank_zero(device):
    y = series(e=12, h=16, w=16, seed=3)[0]
    y[:, :8] = 0
    r = solvers.solve("mppca", t(y).to(device), block=4, shifts="none")
    for key in ("rank", "sigma", "image"):
        assert r.outputs[key][..., :8, :].abs().max().item() == 0, key
    assert r.outputs["rank"][8:].min().item() >= 1


@pytest.mark.parametrize("device", DEVICES)
def test_a_signal_that_reaches_its_rank_keeps_the_subspace(device):
    """Converged, the guard vectors are rounding of the leading ones; no item then needs a full step."""
    y = t(fid(256, noise=0.01)[0][None, None]).to(device)
    r = solvers.solve("cadzow", y, rank=3, max_iter=20)
    assert r.info["full_eigh_steps"].item() == 0 and r.info["subspace_steps"].item() == 20
