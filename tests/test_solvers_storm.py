"""``storm`` and ``storm_nufft`` against the dense linear system in complex128, and the graph of
``graph_laplacian``. CUDA against the host is in ``test_solvers_priors_cuda.py``."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import dft2, lattice, moving, radial_problem
from _prior_problems import flat, off
from _series_problems import cartesian_system, radial_system
from _solver_problems import rel
from spectramr_io import solvers


def dense(a, y, graph, lam):
    """``(A^H A + lam L) x = A^H y``."""
    n = a.shape[1] // len(graph)
    full = np.kron(graph.numpy().astype(np.complex128), np.eye(n))
    return np.linalg.solve(a.conj().T @ a + lam * full, a.conj().T @ y), full


def held(r, a, y, graph, bound, weight=0.1):
    lam = float(r.info["lambda_absolute"].flatten()[0])
    assert lam == pytest.approx(weight * float(r.info["lipschitz"].flatten()[0]), rel=1e-6)
    want, full = dense(a, y, graph, lam)
    x = flat(r.image)
    err = off(x, want)
    print(f"{r.status()}: {err:.1e} from the dense solution")
    assert r.status() == ["converged"] and err < bound
    value = 0.5 * np.linalg.norm(a @ x - y) ** 2 + lam / 2 * np.vdot(x, full @ x).real
    assert float(r.info["objective"].flatten()[0]) == pytest.approx(value, rel=1e-4)


def test_storm_is_the_dense_solution():
    maps, truth = moving(frames=6, h=12, w=10)[2:]
    # Interleaved lines: the frames' own line masks all fall on the same 5 of 10 here.
    mask = lattice(6, 10, 2, 2, 12)
    k = (dft2(maps.to(torch.complex128) * truth[:, None]) * mask[:, None]).to(torch.complex64)
    graph = solvers.graph_laplacian(truth.flatten(1), neighbours=2)
    a, y = cartesian_system(mask, maps), k.numpy().astype(np.complex128).ravel()
    kw = {"mask": mask, "maps": maps, "arrays": {"laplacian": graph}, "max_iter": 2000}
    r = solvers.solve("storm", k, lam=0.1, tol=1e-6, **kw)
    held(r, a, y, graph, 1e-5)


def test_a_complex_graph_is_not_its_transpose():
    maps, truth = moving(frames=4, h=12, w=10)[2:]
    mask = lattice(4, 10, 2, 2, 12)
    ramp = torch.polar(torch.ones(4, dtype=torch.float64), 0.9 * torch.arange(4.0).double())
    k = (dft2(maps.to(torch.complex128) * (ramp[:, None, None] * truth)[:, None])) * mask[:, None]
    k = k.to(torch.complex64)
    # W_ij = exp(i 0.9 (i - j)): the penalty is 0 on frames that follow the ramp.
    graph = (4 * torch.eye(4) - ramp[:, None] * ramp.conj()).to(torch.complex64)
    a, y = cartesian_system(mask, maps), k.numpy().astype(np.complex128).ravel()
    kw = {"mask": mask, "maps": maps, "max_iter": 2000, "tol": 1e-6, "lam": 0.1}
    r = solvers.solve("storm", k, arrays={"laplacian": graph}, **kw)
    held(r, a, y, graph, 1e-5)
    other = solvers.solve("storm", k, arrays={"laplacian": graph.T.contiguous()}, **kw)
    assert rel(other.image, r.image) > 0.05


def test_the_penalty_is_that_of_the_differences():
    n = torch.randn(5, 7, generator=torch.Generator().manual_seed(2))
    graph = solvers.graph_laplacian(n).to(torch.complex128)
    x = torch.randn(5, 30, dtype=torch.complex128, generator=torch.Generator().manual_seed(3))
    w = torch.diag(graph.diagonal()) - graph
    pairs = (x[:, None] - x[None]).abs().square().sum(-1)
    half = 0.5 * torch.vdot(x.flatten(), (graph @ x).flatten()).real
    assert half == pytest.approx(float(0.25 * (w.real * pairs).sum()), rel=1e-6)


def test_storm_nufft_is_the_dense_solution():
    k, maps, traj, truth = radial_problem(frames=4, spokes=24, h=12, w=10)
    graph = solvers.graph_laplacian(truth.flatten(1))
    a, y = radial_system(traj, maps), k.numpy().astype(np.complex128).ravel()
    arrays = {"trajectory": traj, "laplacian": graph}
    r = solvers.solve("storm_nufft", k, maps=maps, arrays=arrays, lam=0.1, tol=1e-6, max_iter=2000)
    held(r, a, y, graph, 2e-4)


def test_a_graph_from_navigators_beats_each_frame_alone():
    """16 frames of a disc that goes back and forth: equal positions come back, and the graph finds
    them in the centre of k-space."""
    k, mask, maps, truth = moving(frames=16, noise=0.02)
    graph = solvers.graph_laplacian(k[..., 14:18, 10:14], neighbours=4)
    kw = {"mask": mask, "maps": maps, "max_iter": 300, "tol": 1e-5}
    best = {}
    for m in range(-3, 2):
        r = solvers.solve("storm", k, lam=10.0**m, arrays={"laplacian": graph}, **kw)
        best["storm"] = min(best.get("storm", 9.0), rel(r.image, truth))
        r = solvers.solve("cg_sense", k, mu=10.0 ** (m - 2), **kw)
        best["cg_sense"] = min(best.get("cg_sense", 9.0), rel(r.image, truth))
    print(best)
    assert best["storm"] < 0.8 * best["cg_sense"]


def test_the_limits_of_the_weight_and_of_the_scale():
    k, mask, maps, _ = moving(frames=4, h=16, w=12)
    whole = 4 * torch.eye(4) - torch.ones(4, 4)
    kw = {"mask": torch.ones_like(mask), "maps": maps, "max_iter": 500, "tol": 1e-6}
    arrays = {"laplacian": whole.to(torch.complex64)}
    r = solvers.solve("storm", k, lam=1e4, arrays=arrays, **kw).image
    assert rel(r, r.mean(0, keepdim=True).expand_as(r)) < 1e-3
    a = solvers.solve("storm", k, lam=0.3, arrays=arrays, **kw).image
    b = solvers.solve("storm", 1e6 * k, lam=0.3, arrays=arrays, **kw).image
    assert rel(b / 1e6, a) < 1e-5


def test_refusals():
    k, mask, maps, _ = moving(frames=4, h=16, w=12)
    kw = {"mask": mask, "maps": maps, "lam": 0.1}
    with pytest.raises(ValueError, match="laplacian"):
        solvers.solve("storm", k, **kw)
    with pytest.raises(ValueError, match=r"laplacian must be \(\d+, \d+\)"):
        solvers.solve("storm", k, arrays={"laplacian": torch.eye(3, dtype=torch.complex64)}, **kw)
    one = torch.eye(4, dtype=torch.complex64)
    for at, value, what in [
        ((0, 1), 1.0, "Hermitian"),
        ((0, 1), torch.nan, None),
        ((2, 2), 1.0 + 0.5j, "real diagonal"),
        ((2, 2), -0.5, "diagonal element 2"),
    ]:
        bad = one.clone()
        bad[at] = value
        with pytest.raises(ValueError, match=what):
            solvers.solve("storm", k, arrays={"laplacian": bad}, **kw)
    # The adjacency matrix in place of the Laplacian: Hermitian, its diagonal 0, eigenvalue -1.
    with pytest.raises(ValueError, match="an eigenvalue below -1.0e-5"):
        solvers.solve("storm", k, arrays={"laplacian": torch.ones(4, 4) + 0j - one}, **kw)
    solvers.solve("storm", k, arrays={"laplacian": 0 * one}, **kw)
    # A diagonal that rounding left below 0, of a frame without neighbours.
    lone = torch.zeros(4, 4, dtype=torch.complex64)
    lone[:2, :2] = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    want = solvers.solve("storm", k, arrays={"laplacian": lone}, **kw).image
    lone[3, 3] = -1e-17
    assert torch.equal(solvers.solve("storm", k, arrays={"laplacian": lone}, **kw).image, want)


@pytest.mark.parametrize("neighbours", [None, 1, 2])
def test_the_laplacian_is_that_of_a_graph(neighbours):
    n = torch.tensor([[0.0], [1.0], [3.0], [3.5]])
    got = solvers.graph_laplacian(n, sigma=2.0, neighbours=neighbours).real.double()
    want = torch.zeros(4, 4, dtype=torch.float64)
    edges = {None: [(i, j) for i in range(4) for j in range(i)], 1: [(1, 0), (3, 2)]}
    edges[2] = [(1, 0), (2, 0), (2, 1), (3, 1), (3, 2)]
    for i, j in edges[neighbours]:
        want[i, j] = want[j, i] = -np.exp(-(float(n[i] - n[j]) ** 2) / 4)
    want -= torch.diag(want.sum(-1))
    assert torch.allclose(got, want, atol=1e-7)
    assert torch.linalg.eigvalsh(got).min() > -1e-7


def test_the_laplacians_refusals_and_equal_frames():
    same = solvers.graph_laplacian(torch.ones(3, 2))
    assert torch.equal(same.real, 3 * torch.eye(3) - torch.ones(3, 3))
    for kw, what in [({"sigma": 0.0}, "sigma"), ({"neighbours": 3}, "neighbours")]:
        with pytest.raises(ValueError, match=what):
            solvers.graph_laplacian(torch.ones(3, 2), **kw)
    with pytest.raises(ValueError, match="NaN"):
        solvers.graph_laplacian(torch.full((3, 2), torch.nan))
