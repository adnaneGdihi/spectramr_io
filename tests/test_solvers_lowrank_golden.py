"""``nuclear``, ``llr`` and ``subspace_cg`` against the third-party goldens of
``tests/goldens/solvers`` (sigpy, NumPy and SciPy on three M4Raw repetitions), on every device."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import rel
from spectramr_io import gpu, solvers

GOLDENS = Path(__file__).parent / "goldens/solvers"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and gpu.available() else [])
PENALTY = {"nuclear_stack": ("nuclear", {}), "llr_fixed_shift_stack": ("llr", {"shift": "fixed"})}


def load(key):
    d = np.load(GOLDENS / "inputs.npz")
    row = json.loads((GOLDENS / "manifest.json").read_text())["goldens"][key]
    want = torch.from_numpy(np.load(GOLDENS / "outputs.npz")[key]).to(torch.complex128)
    data = {n: torch.from_numpy(d[f"stack_{n}"]) for n in ("kspace", "maps", "mask", "basis")}
    return data, row, want


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", PENALTY)
def test_a_penalty_follows_the_reference_iterate_and_objective(key, device):
    data, row, want = load(key)
    name, extra = PENALTY[key]
    k, maps, mask = (data[n].to(device) for n in ("kspace", "maps", "mask"))
    kw = {"mask": mask, "maps": maps[None], "lam": row["params"]["lambda_rel"], "tol": 0.0} | extra
    r = solvers.solve(name, k, max_iter=50, **kw)
    err = rel(r.image.cpu(), want)
    print(f"{key} {device}: iterate 50 rel l2 {err:.2e}")
    assert err <= row["tolerance"]["rel_l2_at_50_iterations"]
    for n, value in row["objective_at"].items():
        got = float(solvers.solve(name, k, max_iter=int(n), **kw).info["objective"])
        print(f"{key} {device}: J at {n} off by {got / value - 1:.2e}")
        assert got <= value * (1 + row["tolerance"]["objective_at_rel"])
    assert got <= row["objective"] * (1 + row["tolerance"]["converged_gap_above_objective"])


@pytest.mark.parametrize("device", DEVICES)
def test_subspace_cg_gives_the_references_coefficients(device):
    data, row, want = load("subspace_cg_stack")
    k, maps, mask, basis = (data[n].to(device) for n in ("kspace", "maps", "mask", "basis"))
    r = solvers.solve(
        "subspace_cg", k, mask=mask, maps=maps[None], arrays={"basis": basis}, tol=0.0,
        mu=row["params"]["mu_abs"], lambda_scale="absolute", max_iter=200,
    )  # fmt: skip
    err = rel(r.outputs["coefficients"].cpu(), want)
    print(f"subspace_cg_stack {device}: rel l2 {err:.2e}")
    assert err <= row["tolerance"]["rel_l2"]
