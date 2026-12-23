"""The splitting lane against the third-party goldens of ``tests/goldens/solvers`` (sigpy, pywt,
NumPy and BART on one M4Raw slice): converged objectives, iterates where the algorithm is the
reference's, and the least-squares solutions.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import rel
from spectramr_io import solvers

HERE = Path(__file__).parent / "goldens" / "solvers"
ROWS = json.loads((HERE / "manifest.json").read_text())["goldens"]
MASKS = ("uniform_r2", "random_r4")
TV_RUNS = {
    "tv_sense_pdhg": {"max_iter": 2000},
    "tv_sense_admm": {"max_iter": 300},
    "split_bregman_tv": {"max_iter": 300},
    "condat_vu_tv": {"max_iter": 3000},
}


@pytest.fixture(scope="module")
def data():
    with np.load(HERE / "inputs.npz") as f:
        return {k: torch.from_numpy(f[k]) for k in f.files}


@pytest.fixture(scope="module")
def outputs():
    with np.load(HERE / "outputs.npz") as f:
        return {k: f[k] for k in f.files}


def solve(data, name, mask, stack=False, **options):
    pre = "stack_" if stack else ""
    m = data["stack_mask" if stack else f"mask_{mask}"]
    return solvers.solve(name, data[f"{pre}kspace"], mask=m, maps=data[f"{pre}maps"], **options)


def within(r, row, tol):
    j, best = float(r.info["objective"]), row["objective"]
    print(f"objective {j:.7e}, golden {best:.7e}, gap {(j - best) / best:+.1e}")
    assert j <= best * (1 + tol)


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("kind", ["iso", "aniso"])
@pytest.mark.parametrize("name", TV_RUNS)
def test_tv_reaches_the_golden_objective(data, name, kind, mask):
    row = ROWS[f"tv_{kind}_{mask}"]
    r = solve(
        data,
        name,
        mask,
        lam=row["params"]["lambda_abs"],
        lambda_scale="absolute",
        tv="isotropic" if kind == "iso" else "anisotropic",
        tol=0.0,
        **TV_RUNS[name],
    )
    within(r, row, row["tolerance"]["converged_gap_above_objective"])


@pytest.mark.parametrize("mask", MASKS)
def test_pogm_reaches_the_l1_wavelet_golden(data, mask):
    row = ROWS[f"l1_wavelet_db4_{mask}"]
    r = solve(
        data,
        "pogm_l1_wavelet",
        mask,
        lam=row["params"]["lambda_abs"],
        lambda_scale="absolute",
        levels=row["params"]["levels"],
        # The golden objective is the reference's at this count.
        max_iter=max(int(n) for n in row["objective_at"]),
        tol=0.0,
    )
    within(r, row, row["tolerance"]["converged_gap_above_objective"])


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("name", ["pcg_sense", "lsqr_sense"])
def test_least_squares_is_the_golden(data, outputs, name, mask):
    row = ROWS[f"cg_sense_{mask}"]
    r = solve(data, name, mask, mu=row["params"]["mu_rel"], max_iter=300, tol=1e-6)
    err = rel(r.image, torch.from_numpy(outputs[f"cg_sense_{mask}"]).reshape(r.image.shape))
    print(f"{name} {mask}: {err:.1e}, {r.info['iterations'].item():.0f} its")
    assert err <= 1e-4


def test_joint_sparsity_is_the_golden(data):
    row = ROWS["joint_l1_wavelet_stack"]
    options = {
        "lam": row["params"]["lambda_abs"],
        "lambda_scale": "absolute",
        "levels": row["params"]["levels"],
        "tol": 0.0,
    }
    for at, want in row["objective_at"].items():
        r = solve(data, "joint_l1_wavelet", None, stack=True, max_iter=int(at), **options)
        j = float(r.info["objective"])
        print(f"joint after {at}: {j:.7e}, golden {want:.7e}")
        if int(at) <= 200:
            assert j == pytest.approx(want, rel=row["tolerance"]["objective_at_rel"])
        else:
            within(r, row, row["tolerance"]["converged_gap_above_objective"])


def test_tgv_reaches_the_sigpy_solution(data):
    meta = json.loads((HERE / "bart.json").read_text())["tgv"]
    with np.load(HERE / "bart_outputs.npz") as f:
        want = torch.from_numpy(f["tgv_uniform_r2"]).to(torch.complex64)
    r = solve(
        data,
        "tgv_sense_pdhg",
        "uniform_r2",
        lam=meta["lambda_abs"],
        lambda_scale="absolute",
        max_iter=8000,
        tol=0.0,
    )
    within(r, meta, 2e-4)
    err = rel(r.image, want.reshape(r.image.shape))
    print(f"tgv against sigpy: {err:.1e}")
    assert err <= 1e-2
