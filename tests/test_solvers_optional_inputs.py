"""Every input and array a solver row lists as optional, left out and given, on the CPU and, where
there is a device, on CUDA. The cases come from ``solver_meta``."""

import re
from pathlib import Path

import pytest
import torch
from _solver_problems import any_call, fft2c, on_cuda
from spectramr_io import gpu, solvers
from test_solvers_fit_lm import FA, TR, vfa
from test_solvers_fit_perfusion import DT, INITIAL, fids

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
    y, _, b1 = vfa(64, 1.0)  # without noise the residual map is rounding alone
    data = torch.from_numpy(y.reshape(len(FA), 8, 8)).to(torch.complex64)
    if key != "b1":
        pytest.fail(f"{name}: teach this test its optional {key}")
    arrays = {"flip_angle": torch.from_numpy(FA)}
    given = arrays | {"b1": torch.from_numpy(b1.reshape(8, 8).copy())}
    return (data, {"arrays": arrays, "tr": TR}), (data, {"arrays": given, "tr": TR})


def ties_call(name, key):
    """:func:`calls` for the FID fit with its optional ties: one phase for all lines."""
    if key != "ties":
        pytest.fail(f"{name}: teach this test its optional {key}")
    data = torch.from_numpy(fids(16, 0.2, seed=1).reshape(-1, 4, 4)).contiguous()
    ties = torch.tensor([-1.0, 1.0, 0.0]).tile(3, 4, 1)
    ties[1:, 3] = torch.tensor([0.0, 1.0, 0.0])
    arrays = {"initial": torch.from_numpy(INITIAL)}
    given = arrays | {"ties": ties}
    return (data, {"arrays": arrays, "dt": DT}), (data, {"arrays": given, "dt": DT})


#: Past this many iterations the small problem is ill-conditioned for some methods: a last-bit
#: change of the data then moves the image by more than the device bound.
MAX_ITER = 10


def calls(name, key):
    """``(data, kwargs)`` without the optional ``key`` and with it."""
    if "flip_angle" in solvers.solver_meta(name)["arrays"]:
        return flip_angle_call(name, key)
    if "ties" in solvers.solver_meta(name)["arrays"]:
        return ties_call(name, key)
    k, kw = any_call(name)
    if spec := solvers.solver_meta(name)["parameters"].get("max_iter"):
        kw["max_iter"] = min(spec["default"], MAX_ITER)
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


def nudged(x):
    """``x`` with about its last bit changed."""
    g = torch.Generator().manual_seed(0)
    return (x * (1 + 6e-8 * torch.randn(x.shape, generator=g))).to(x.dtype)


def moved(out, want):
    """``max |out - want| / max |want|``."""
    return float((out.cpu() - want).abs().max() / want.abs().max().clamp(min=1e-30))


@pytest.mark.parametrize(("name", "key"), cases(), ids=lambda v: v)
def test_left_out_and_given(name, key):
    for what, (data, kw) in zip(("without", "with"), calls(name, key), strict=True):
        host = solvers.solve(name, data, **kw)
        for out in host.outputs.values():
            assert torch.isfinite(out).all(), what
        # The problem determines the answer well enough for the device bound to mean something.
        if data is None:
            again = solvers.solve(name, data, **kw | {"adjoint": nudged(kw["adjoint"])})
        else:
            again = solvers.solve(name, nudged(data), **kw)
        for out, want in host.outputs.items():
            err = moved(again.outputs[out], want)
            assert err <= bounds()[name] / 4, (what, out, "host, nudged data", err)
        if not CUDA:
            continue
        kw = on_cuda(kw)
        dev = solvers.solve(name, data if data is None else data.cuda(), **kw)
        for out, want in host.outputs.items():
            err = moved(dev.outputs[out], want)
            print(f"{name} {what} {key} {out}: {err:.2e}")
            assert err <= bounds()[name], (what, out, err)
