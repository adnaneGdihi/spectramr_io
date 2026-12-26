"""Every input and array a solver row lists as optional, left out and given, on the CPU and, where
there is a device, on CUDA. The cases come from ``solver_meta``."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch
from _solver_problems import (
    any_call,
    columns,
    fft2c,
    flips_within,
    line_mask,
    on_cuda,
    synthetic,
)
from spectramr_io import gpu, solvers
from test_solvers_bssfp import even, solve_arguments, steady_state
from test_solvers_despot2 import TR as DESPOT_TR
from test_solvers_despot2 import steady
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


def despot2_call(name, key):
    """:func:`flip_angle_call` for ``despot2``, whose T1 map is required. 64 angles and a relative
    residual of 0.2 keep every output's response to rounding under a quarter of the bound."""
    if key != "b1":
        pytest.fail(f"{name}: teach this test its optional {key}")
    g = np.random.default_rng(3)
    t1, t2 = g.uniform(600, 1200, (8, 8)), g.uniform(50, 120, (8, 8))
    angles = np.linspace(10.0, 70.0, 64)
    misfit = 1 + 0.2 * np.cos(np.pi * np.arange(64))[:, None, None]
    y = torch.from_numpy(np.abs(steady(t1, t2, angles) * misfit).astype(np.complex64))

    def real(x):
        return torch.from_numpy(x.astype(np.float32))

    arrays = {"flip_angle": real(angles), "t1": real(t1)}
    kw = {"tr": DESPOT_TR, "noise_sigma": 1e-3, "max_residual": 1.0}
    given = arrays | {"b1": real(g.uniform(0.9, 1.1, (8, 8)))}
    return (y, kw | {"arrays": arrays}), (y, kw | {"arrays": given})


def phase_cycle_call(name, key):
    """:func:`calls` for a fit over the phase cycle, whose misfit keeps the residual off rounding."""
    if key != "b1":
        pytest.fail(f"{name}: teach this test its optional {key}")
    g, degrees = np.random.default_rng(3), even(64)
    t1, t2 = g.uniform(300, 600, (8, 8)), g.uniform(60, 120, (8, 8))
    y = steady_state(t1, t2, g.uniform(-40, 40, (8, 8)), degrees)
    y = y * (1 + 0.2 * np.cos(np.pi * np.arange(64)))[:, None, None]
    kw = {"noise_sigma": 1e-4, "max_residual": 1.0}
    b1 = g.uniform(0.9, 1.1, (8, 8))
    return solve_arguments(y, degrees, **kw), solve_arguments(y, degrees, b1=b1, **kw)


def flip_angle_call(name, key):
    """:func:`calls` for a fit over flip angles with an optional B1 map."""
    if name == "despot2":
        return despot2_call(name, key)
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


def blip_call(key):
    """:func:`calls` for ``blip``, on a series its dictionary holds: every voxel carries one atom,
    with a phase of its own per frame so that no two atoms tie, and a failed voxel would be NaN."""
    if key != "weights":
        pytest.fail(f"blip: teach this test its optional {key}")
    _, maps = synthetic(items=1, coils=4, h=32, w=24)
    g = torch.Generator().manual_seed(2)
    phase = 6.2831853 * torch.rand(32, 12, generator=g)
    atoms = torch.polar(torch.ones(32, 12), phase) / 12**0.5
    series = atoms[torch.randint(32, (32, 24), generator=g)].permute(2, 0, 1)
    series = series * (0.5 + 0.5 * torch.rand(32, 24, generator=g))
    mask = line_mask(24, 2, 6).reshape(24).expand(12, 32, 24).contiguous()
    k = (mask.unsqueeze(1) * fft2c(maps[:1] * series.unsqueeze(1))).contiguous()
    arrays = {"dictionary": atoms, "table": torch.arange(32.0).reshape(32, 1)}
    kw = {"mask": mask, "maps": maps[:1], "arrays": arrays, "max_iter": MAX_ITER}
    weights = (mask * torch.linspace(0.5, 1.0, 24)).contiguous()
    return (k, kw), (k, kw | {"weights": weights})


def lattice_call(name, key):
    """:func:`calls` for the methods of a line lattice with a few lines about the centre."""
    k, maps = synthetic(items=1, coils=4, h=32, w=24)
    g = torch.Generator().manual_seed(1)
    k = k + 0.01 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    kw = {"mask": columns(24, 2, 8, 32)}
    if (name, key) == ("pils", "centres"):
        given = kw | {"arrays": {key: torch.tensor([20.0, 11.0, 4.0, 11.0])}}
    elif (name, key) == ("smash", "maps"):  # maps or calibration lines, never both
        kw["calibration"] = "vd_auto"
        given = {"mask": kw["mask"], "maps": maps, "lam": 0.1}
    elif (name, key) == ("smash", "composite"):
        kw["calibration"] = "auto"
        given = kw | {"arrays": {key: torch.tensor([1, 1j, -1, 0.5 - 1j])}}
    else:
        pytest.fail(f"{name}: teach this test its optional {key}")
    return (k, kw), (k, given)


#: Past this many iterations the small problem is ill-conditioned for some methods: a last-bit
#: change of the data then moves the image by more than the device bound.
def contrast_call(name, key):
    """:func:`calls` for the optional map of ``mtsat`` and ``cest_asym``."""
    if (name, key) not in (("mtsat", "b1"), ("cest_asym", "shift")):
        pytest.fail(f"{name}: teach this test its optional {key}")
    g = np.random.default_rng(3)

    def real(x):
        return torch.from_numpy(np.asarray(x, np.float32))

    if name == "mtsat":
        level = g.uniform(500, 1500, (8, 8))
        y = np.stack([level * s for s in (0.10, 0.07, 0.08)])
        arrays = {"flip_angle": real([6, 20, 6]), "tr": real([25, 18, 25])}
        extra, kw = real(g.uniform(0.9, 1.1, (8, 8))), {}
    else:
        offsets = np.concatenate([[-300.0], np.arange(-6.0, 6.1, 0.5)])
        o = offsets[:, None, None]
        y = g.uniform(500, 1500, (8, 8)) * np.where(
            o < -100, 1.0, 1 - 0.8 / (1 + o**2) - 0.1 / (1 + (o - 3.5) ** 2)
        )
        arrays = {"offsets": real(offsets)}
        extra, kw = real(g.uniform(-0.3, 0.3, (8, 8))), {"offset": 3.5}
    data = torch.from_numpy(y.astype(np.complex64))
    return (data, {"arrays": arrays, **kw}), (data, {"arrays": arrays | {key: extra}, **kw})


MAX_ITER = 10
#: Settings under which a method's answer is determined well enough; the reason for ``nlcg`` is in the
#: documentation of its ``smoothing``. ``jsense``'s default ``map_ridge`` leaves the maps of so
#: small a problem free where nothing is measured.
SETTINGS = {"nlcg": {"smoothing": 1e-2}, "jsense": {"map_ridge": 1e-2}}


def epi_call(key):
    """:func:`calls` for ``epi_ghost``: the given array states the default, or two segments."""
    k, kw = any_call("epi_ghost")
    h = k.shape[-2]
    values = {
        "polarity": torch.tensor([1.0, -1.0]).repeat(h // 2),
        "reference_polarity": torch.tensor([1.0, -1.0, 1.0]),
        "segment": torch.zeros(h),
    }
    if key not in values:
        pytest.fail(f"epi_ghost: teach this test its optional {key}")
    return (k, kw), (k, {"arrays": kw["arrays"] | {key: values[key]}})


def calls(name, key):
    """``(data, kwargs)`` without the optional ``key`` and with it."""
    if name == "epi_ghost":
        return epi_call(key)
    if name in ("pils", "smash"):
        return lattice_call(name, key)
    if name == "blip":
        return blip_call(key)
    if "phase_cycle" in solvers.solver_meta(name)["arrays"]:
        return phase_cycle_call(name, key)
    if name in ("mtsat", "cest_asym"):
        return contrast_call(name, key)
    if "flip_angle" in solvers.solver_meta(name)["arrays"]:
        return flip_angle_call(name, key)
    if "ties" in solvers.solver_meta(name)["arrays"]:
        return ties_call(name, key)
    k, kw = any_call(name)
    kw |= SETTINGS.get(name, {})
    if spec := solvers.solver_meta(name)["parameters"].get("max_iter"):
        kw["max_iter"] = min(spec["default"], MAX_ITER)
    without, given = dict(kw), dict(kw)
    if key in ("mask", "maps"):
        del without[key]
        # Without a mask the unwrapping of a phasor refuses exact zeros; velocities stay real.
        if key == "mask" and name.startswith("unwrap"):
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
    elif key == "noise_covariance":
        del without["arrays"]
    elif key == "calibration":  # every sample, where the mask's own block is a part of them
        given["arrays"] = {key: k.contiguous()}
    elif key == "adjoint":
        given["adjoint"] = adjoint_of(k, kw)
        return (k, without), (None, given)
    elif (name, key) == ("spirit", "prior"):
        given |= {"arrays": {"prior": 0.5 * k}, "prior_weight": 0.1}
    elif (name, key) in (("constrained_sense", "support"), ("constrained_sense", "phase")):
        h, w = k.shape[-2:]
        array = torch.ones(h, w)
        if key == "support":
            array[:, : w // 4] = 0
        else:
            array = torch.polar(array, torch.linspace(-1.0, 1.0, w).expand(h, w))
            given["values"] = "phase"
        given["arrays"] = {key: array}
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
        # An iteration count is no map: the nudge's flips are what the device is held to.
        maps = {out: v for out, v in host.outputs.items() if out != "iterations"}
        for out, want in maps.items():
            err = moved(again.outputs[out], want)
            assert err <= bounds()[name] / 4, (what, out, "host, nudged data", err)
        if not CUDA:
            continue
        kw = on_cuda(kw)
        dev = solvers.solve(name, data if data is None else data.cuda(), **kw)
        if "iterations" in host.outputs:
            counts = (dev.outputs["iterations"].cpu(), host.outputs["iterations"])
            assert flips_within(*counts, again.outputs["iterations"]), (what, "iterations")
        for out, want in maps.items():
            err = moved(dev.outputs[out], want)
            print(f"{name} {what} {key} {out}: {err:.2e}")
            assert err <= bounds()[name], (what, out, err)
