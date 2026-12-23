"""Every input and array a solver row lists as optional, left out and given, on the CPU and, where
there is a device, on CUDA. The cases come from ``solver_meta``."""

import re
from pathlib import Path

import pytest
import torch
from _solver_problems import any_call, fft2c, on_cuda
from spectramr_io import gpu, solvers
from test_solvers_fit_lm import FA, TR, vfa

CUDA = torch.cuda.is_available() and gpu.available()
SOURCES = Path(__file__).parents[1] / "crates/spectramr_io/src/backend/cuda"


def bounds():
    """``max |cuda - cpu| / peak`` of each method, from the rows of the lanes' precision tables."""
    out = {}
    for path in SOURCES.rglob("*.rs"):
        text = path.read_text()
        out |= re.findall(r'"solver:(\w+)",\s*[\w:]*RelPeak\(([\de.-]+)\)', text)
        if held := re.search(r"const fn held\(.*?RelPeak\(([\de.-]+)\)", text, re.S):
            out |= dict.fromkeys(re.findall(r'held\("solver:(\w+)"\)', text), held[1])
    return {name: float(v) for name, v in out.items()}


def cases():
    rows = {n: solvers.solver_meta(n) for n in solvers.list_solvers()}
    return [
        (name, key)
        for name, m in rows.items()
        for key in [*m["optional"], *(a for a, spec in m["arrays"].items() if not spec["required"])]
    ]


def adjoint_of(k, kw):
    """``A^H y`` of the small problem; off the grid its samples are the full grid's."""
    maps = kw["maps"]
    k = k.reshape(*k.shape[:-1], *maps.shape[-2:]) if k.dim() == 3 else k
    mask = kw["mask"] if "mask" in kw else kw["weights"].reshape(-1, 1, *maps.shape[-2:])
    mask = mask.unsqueeze(-3) if mask.dim() == 3 else mask
    return (maps.conj() * fft2c(mask * k, inverse=True)).sum(-3).contiguous()


def flip_angle_call(name, key):
    """:func:`calls` for a fit over flip angles with an optional B1 map."""
    y, _, b1 = vfa(64, 0.0)
    data = torch.from_numpy(y.reshape(len(FA), 8, 8)).to(torch.complex64)
    if key != "b1":
        pytest.fail(f"{name}: teach this test its optional {key}")
    arrays = {"flip_angle": torch.from_numpy(FA)}
    given = arrays | {"b1": torch.from_numpy(b1.reshape(8, 8).copy())}
    return (data, {"arrays": arrays, "tr": TR}), (data, {"arrays": given, "tr": TR})


def calls(name, key):
    """``(data, kwargs)`` without the optional ``key`` and with it."""
    if "flip_angle" in solvers.solver_meta(name)["arrays"]:
        return flip_angle_call(name, key)
    k, kw = any_call(name)
    without, given = dict(kw), dict(kw)
    if key in ("mask", "maps"):
        del without[key]
        # Without a mask the unwrapping of a phasor refuses exact zeros; velocities stay real.
        if key == "mask" and "venc" not in solvers.solver_meta(name)["parameters"]:
            k = torch.polar(torch.ones_like(k.real), 10 * k.real)
    elif key == "weights":
        samples = without.pop("weights", None)
        without.pop("density", None)
        if samples is None:  # on the grid: weights of the measured samples
            samples = kw["mask"] * torch.linspace(0.5, 1.0, kw["mask"].shape[-1])
        given["weights"] = samples.contiguous()
        if "density" in solvers.solver_meta(name)["parameters"]:
            given["density"] = "given"
    elif key in ("x_init", "x_ref"):
        given[key] = 0.5 * solvers.solve(name, k, **without).image
    elif key == "adjoint":
        given["adjoint"] = adjoint_of(k, kw)
        return (k, without), (None, given)
    else:
        pytest.fail(f"{name}: teach this test its optional {key}")
    return (k, without), (k, given)


@pytest.mark.parametrize(("name", "key"), cases(), ids=lambda v: v)
def test_left_out_and_given(name, key):
    for what, (data, kw) in zip(("without", "with"), calls(name, key), strict=True):
        host = solvers.solve(name, data, **kw)
        for out in host.outputs.values():
            assert torch.isfinite(out).all(), what
        if not CUDA:
            continue
        kw = on_cuda(kw)
        dev = solvers.solve(name, data if data is None else data.cuda(), **kw)
        for out, want in host.outputs.items():
            peak = float(want.abs().max().clamp(min=1e-30))
            err = float((dev.outputs[out].cpu() - want).abs().max()) / peak
            print(f"{name} {what} {key} {out}: {err:.2e}")
            assert err <= bounds()[name], (what, out, err)
