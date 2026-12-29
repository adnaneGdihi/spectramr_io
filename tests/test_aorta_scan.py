"""What a phase-contrast scan of a slab gives back of the flow in the aorta: ascending, over the arch and descending."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body
from spectramr_io import aorta_anatomy as aa
from spectramr_io.net_volume import stack_grid
from spectramr_io.phase_contrast import reconstruct_velocity
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.vessel_net import lumen
from spectramr_io.vessel_volume import vessel_flow

STEP, LAYERS = 3.0, 102
#: The share of the output that passes each plane.
PLANES = {"ascending": 1.0, "arch": 1.0 - 23.6 / 99.3, "descending": 67.0 / 99.3}


def test_a_scan_gives_back_the_flow_in_three_planes():
    layers = body(step=STEP, slices=LAYERS)
    net = aa.thoracic_net(layers[0].record)
    beat, path = aa.aortic_speeds(net), net.parts["aorta"]
    painted = aa.paint_in_chest(layers, {"thoracic_aorta": net})
    # Blood with contrast agent: without it the fat beside the lumen is brighter and takes 6 to 21 % of the flow.
    blood = painted[0].label_names.index("blood")
    painted = tuple(replace(m, t1_ms=torch.where(m.labels == blood, 200.0, m.t1_ms).float()) for m in painted)
    # The first of four frames is at the peak of systole.
    flow = replace(vessel_flow(painted, speeds={"thoracic_aorta": beat}, profile="plug", frames=4), frame=0)
    n = layers[0].pd.shape[-1]
    scan = acquire_volume_phase_contrast(
        painted, ScannerCondition(3.0, 1, coil_seed=0), flow=flow, matrix=(LAYERS, n, n), slab_mm=LAYERS * STEP,
        venc_cm_s=220.0, noise_seed=0, tr_ms=12.0, te_ms=5.0, flip_deg=20.0, dummies=400,
    )  # fmt: skip
    seen = torch.as_tensor(reconstruct_velocity(scan))[0].reshape(3, -1).double()
    grid = stack_grid(painted)
    cells = lumen(net, grid, "cpu")
    index = grid.flat(cells.at)
    line, _, tangent = path.dense(0.5)
    systole = float(flow.waves_cm_s[0][0])
    whole = systole * math.pi * path.radius_mm**2
    for name, share in PLANES.items():
        near = (index >= 0) & (cells.part == 0) & ((cells.along_mm - aa.landmarks_mm(path)[name]).abs() < 7.5)
        way = torch.as_tensor(tangent[np.searchsorted(line, cells.along_mm[near].numpy()).clip(0, len(line) - 1)]).T
        got = float((seen[:, index[near]] * way).sum()) * STEP**3 / 15.0 / whole
        assert got == pytest.approx(share, rel=0.05), name
