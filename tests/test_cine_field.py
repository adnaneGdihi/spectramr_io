"""A cine whose render gives each state the field of its own breath. SIMULATED."""

from dataclasses import replace

import numpy as np
import pytest
import test_cine_inflow as fresh
import torch
from _error_problems import relative
from spectramr_io import patient_motion as pm
from spectramr_io.cine import acquire_cine
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import patient_b0
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.scanner_running import play_running
from test_cine import BREATH, FOV, HEART, SCANNER, N, painter, seq  # noqa: F401
from test_scanner_closed import devices


@pytest.mark.parametrize("device", devices())
def test_each_line_sees_the_field_of_its_breath(seq, device):  # noqa: F811
    spec = PatientSpec("heart", "healthy", 3)
    grid = {"matrix": N, "fov_mm": FOV, "field_t": 1.5, "device": device}
    of = lambda p: patient_b0(spec, **grid, phase=p, shim_phase=(0.0, 0.0))  # noqa: E731
    rest, bare = of((0.0, 0.0)), painter(device)
    scanner = replace(SCANNER, b0_hz=rest)
    render = lambda ps: [  # noqa: E731
        carry_b0(m, of(p) - rest) for m, p in zip(bare(ps), ps, strict=True)
    ]
    physiology = pm.Physiology(BREATH, HEART, levels=5)
    kw = {"matrix": (N, N), "frames": 4, "noise_seed": None}
    got = acquire_cine(seq, render, scanner, physiology, **kw)
    frozen = acquire_cine(seq, bare, scanner, physiology, **kw)
    readout = np.argsort([round(float(e.k[N // 2][1]) * FOV * 1e-3) for e in seq.timeline()])
    row, off, old = N // 2, [], []
    for f in range(4):
        at = np.array([[got.breath[f, row], got.contraction[f, row]]])
        phase = tuple(float(v) for v in physiology.rounded(at)[0])
        there = replace(scanner, b0_hz=of(phase))
        want = play_running(seq, bare([phase]), there, matrix=(N, N)).signal[0]
        want = want[:, int(readout[row])].cpu()
        off.append(relative(got.kspace[f, :, row].cpu(), want))
        old.append(relative(frozen.kspace[f, :, row].cpu(), want))
    print("own field", off, "frozen field", old)
    assert max(off) < 1e-3 < 1e-2 < max(old)


@pytest.mark.parametrize("family", ["balanced_ssfp", "gradient_echo"])
def test_fresh_blood_takes_the_field_of_its_own_state(family):
    echo = {"te_ms": 2.0} if family == "gradient_echo" else {}
    played = fresh.sequence(family, flip_deg=30.0, **echo)
    bare = fresh.painter()
    grid = bare([(0.0, 0.0)])[0].pd
    across = torch.linspace(-60.0, 60.0, grid.shape[1], dtype=torch.float64).expand(grid.shape)
    # Hz of a state, and the scan whose magnet has that of one state for all.
    of = lambda p: (1.0 - 2.0 * p[1]) * across  # noqa: E731
    moving = lambda ps: [carry_b0(m, of(p)) for m, p in zip(bare(ps), ps, strict=True)]  # noqa: E731
    kw = {"matrix": (fresh.N, fresh.N), "frames": 4, "noise_seed": None}
    scan = lambda render, scanner, **more: acquire_cine(  # noqa: E731
        played, render, scanner, pm.Physiology(None, fresh.HEART), **kw, **more
    )
    got, rest = (scan(moving, fresh.SCANNER, inflow=v) for v in (True, False))
    ends = [int(np.argmin(got.states[:, 1])), int(np.argmax(got.states[:, 1]))]
    assert got.states[ends[1], 1] - got.states[ends[0], 1] > 0.5
    for row in ends:
        state = tuple(float(v) for v in got.states[row])
        want = scan(bare, replace(fresh.SCANNER, b0_hz=of(state)), inflow=True).still[row]
        alone = rest.still[int(np.argmin(np.abs(rest.states - got.states[row]).sum(1)))]
        assert (got.still[row] - want).norm() < 1e-2 * (want - alone).norm()
        assert (want - alone).norm() > 1e-2 * want.norm()
