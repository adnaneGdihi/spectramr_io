"""Blood that slows down along its way: the scan of a slab against particles that follow their streamlines."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.flow_moments import encoding_centre, readout_times
from spectramr_io.image_grid import centred_image
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast import encoding_files, reconstruct_velocity
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.vessel_wall import Walls

N, NZ, VOXEL, FINE = 12, 30, 3.0, 3
CENTRE = NZ // 2 * N + N // 2
TIMES: dict[str, Any] = {"tr_ms": 12.0, "te_ms": 5.0, "flip_deg": 20.0, "venc_cm_s": 400.0}
SLOWER: dict[str, Any] = {**TIMES, "tr_ms": 600.0, "venc_cm_s": 200.0}
STEP = 1e-5
#: A coil that sees all places alike, as the particles are seen.
PLAIN = ScannerCondition(
    3.0, 1, coil_seed=None, coil_maps=torch.ones((1, N * FINE, N * FINE), dtype=torch.complex64)
)


def jet(p):
    """``(3, n)`` m/s at ``p`` m: a core of 3.5 m/s that widens from 5 to 11 mm over 80 mm. Free of divergence."""
    around, share = p[:2], ((p[2] + 0.04) / 0.08).clamp(0, 1)
    a = 5e-3 + 6e-3 * share**2 * (3 - 2 * share)
    wider = 6e-3 * 6 * share * (1 - share) / 0.08
    size = 3.1 * 25e-6 * torch.exp(-around.square().sum(0) / a**2) / a**2
    return torch.cat([size * wider / a * around, (0.4 + size)[None]])


@lru_cache(maxsize=1)
def tube():
    """Layers of blood alone in a tube along z, their flow with the speeds of :func:`jet`, and its cells in m."""
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=N * VOXEL, slices=NZ * FINE,
        slice_mm=VOXEL / FINE, field_t=3.0, oversample=FINE,
    )  # fmt: skip
    layers = vv.paint_vessels(layers, {"p": vv.Path([[0, 0, -60], [0, 0, 60]], 12.5)})
    blood = layers[0].label_names.index("blood")
    layers = [replace(m, pd=torch.where(m.labels == blood, m.pd, 0.0)) for m in layers]
    flow = vv.vessel_flow(
        layers,
        frames=1,
        speeds={"p": vf.Vessel(100.0, 100.0, (0, 0, 1))},
        profile="plug",
        inflow=False,
    )
    index = np.unravel_index(flow.cells.numpy(), flow.shape)[::-1]
    # Voxel n // 2 of a scan has its middle at zero.
    at = [
        ((i + 0.5) / FINE - n // 2 - 0.5) * VOXEL * 1e-3
        for i, n in zip(index, (N, N, NZ), strict=True)
    ]
    at = torch.as_tensor(np.stack(at))
    return layers, replace(flow, frame=0, unit=jet(at).float()), at


def files():
    return encoding_files(
        ("x", "y", "z"), "compensated", {"dummies": 0}, field_t=3.0, centre=CENTRE, matrix=(N, N), fov_mm=(N * VOXEL,) * 2,
        slice_mm=NZ * VOXEL, partitions=NZ, **TIMES,
    )  # fmt: skip


def of_particles(at):
    """The image of ``at`` at the excitation, each on its streamline: ``(encoding, nz, ny, nx)``."""
    seqs = files()[0]
    times = readout_times(seqs[0], 3.0)[CENTRE]
    count = math.ceil(times[-1] / STEP) + 1

    def played(seq, line):
        start = seq.timeline()[line].t_excitation_s + STEP / 2
        return (
            torch.as_tensor(seq.gradients(STEP, start_s=start, duration_s=(count - 1) * STEP))
            * GAMMA_HZ_PER_T
            * STEP
        )

    base = torch.stack([played(s, CENTRE) for s in seqs])
    more = [(played(seqs[0], CENTRE + step) - base[0])[:, axis] for step, axis in ((1, 1), (N, 2))]
    turns, across = (
        torch.zeros((4, at.shape[1]), dtype=torch.float64),
        torch.zeros((2, at.shape[1]), dtype=torch.float64),
    )
    ends = np.searchsorted((np.arange(count) + 0.5) * STEP, times).tolist()
    rows, p = [], at.clone()
    for i in range(count):
        rows += [turns.clone()] * ends.count(i)
        middle = p + STEP / 2 * jet(p)
        turns += base[:, i] @ middle
        across += torch.stack([more[0][i] * middle[1], more[1][i] * middle[2]])
        p = p + STEP * jet(middle)
    lines = [torch.arange(n) - n // 2 for n in (N, NZ)]
    wave = lambda t: torch.polar(torch.ones_like(t), -2 * math.pi * t).to(torch.complex64)  # noqa: E731
    encoded = (
        wave(lines[1][:, None] * across[1])[:, None] * wave(lines[0][:, None] * across[0])
    ).flatten(0, 1)
    k = (
        torch.stack([encoded @ wave(row).mT for row in rows], -1)
        .permute(1, 0, 2)
        .reshape(4, NZ, N, N)
    )
    return centred_image(k, dims=(1, 2, 3))


def scanned(flow, layers):
    return acquire_volume_phase_contrast(
        layers, PLAIN, flow=flow, matrix=(NZ, N, N), slab_mm=NZ * VOXEL, noise_seed=None,
        dummies=2000, **TIMES,
    )  # fmt: skip


def test_the_encoding_has_its_middle_between_its_lobes():
    seqs, _, venc = files()
    middle = [encoding_centre(seqs[0], s, 3.0, CENTRE) for s in seqs[1:]]
    assert np.ptp(middle) < 1e-6 and 0.5e-3 < middle[0] < 2.5e-3
    # Blood with a speed of v0 + a t gathers the phase of its speed at that moment.
    t = (np.arange(500) + 0.5) * 1e-5
    start = seqs[0].timeline()[CENTRE].t_excitation_s + 5e-6
    apart = [s.gradients(1e-5, start_s=start, duration_s=499e-5)[:, 2] for s in (seqs[0], seqs[3])]
    turns = GAMMA_HZ_PER_T * 1e-5 * ((apart[1] - apart[0]) @ (2.0 * t - 0.5 * 150.0 * t**2))
    assert -turns * 2 * venc[2] / 100 == pytest.approx(2.0 - 150.0 * middle[2], abs=0.01)


def test_a_jet_reads_as_particles_on_their_streamlines_do(monkeypatch):
    layers, flow, at = tube()
    image = of_particles(at)
    seen = (
        torch.stack([(e * image[0].conj()).angle() for e in image[1:]])
        * TIMES["venc_cm_s"]
        / math.pi
    )
    scan = scanned(flow, layers)
    z = (torch.arange(NZ) - NZ // 2) * VOXEL
    keep = (scan.blood_fraction > 0.99) & ((z > -15) & (z < 30))[:, None, None]
    speed = lambda v: v[:, keep].norm(dim=0)  # noqa: E731
    fast = lambda v: float(speed(v).quantile(0.98))  # noqa: E731
    away = lambda v: float((v - seen)[:, keep].square().sum(0).mean().sqrt())  # noqa: E731
    now = reconstruct_velocity(scan)[0].double()
    assert 0.5e-3 < scan.record["velocity_at_s"] < 2.5e-3
    assert away(now) < 1.0 and fast(now) == pytest.approx(fast(seen), rel=0.01)
    # What is left over the truth is the way of the blood between encoding and echo, as on a scanner.
    assert fast(seen) > 1.05 * fast(scan.velocity_cm_s[0].double())
    # With the velocity it has at the excitation the blood reads too fast.
    monkeypatch.setattr("spectramr_io.phase_contrast_volume.encoding_centre", lambda *a: 0.0)
    before = reconstruct_velocity(scanned(flow, layers))[0].double()
    assert away(before) > 5 * away(now) and fast(before) > 1.04 * fast(seen)


def test_blood_that_moving_walls_let_in_is_placed_alike():
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=16, fov_mm=48.0, slices=4, slice_mm=6.0, field_t=3.0,
    )  # fmt: skip
    layers = vv.paint_vessels(layers, {"p": vv.Path([[0, 0, -20], [0, 0, 20]], 9.0)})
    flow = vv.vessel_flow(
        layers, frames=4, speeds={"p": vf.Vessel(100.0, 20.0, (0, 0, 1))}, inflow=False,
        heartbeat=Heartbeat(rr_ms=800.0), walls=Walls({"p": 0.2}),
    )  # fmt: skip
    assert flow.taken().placed_s == 0.0
    late = flow.placed(2e-3)
    assert late.placed_s == late.taken().placed_s == 2e-3
    assert replace(late, frame=1).taken().placed_s == 2e-3


@pytest.mark.parametrize("moves", [False, True])
@pytest.mark.parametrize("axis", ["x", "z"])
def test_the_played_scan_places_the_blood_alike(axis, moves):
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=8, fov_mm=48.0, slices=4, slice_mm=6.0, field_t=3.0,
    )  # fmt: skip
    way = {"x": [[-30, 0, 0], [30, 0, 0]], "z": [[0, 0, -20], [0, 0, 20]]}[axis]
    layers = vv.paint_vessels(layers, {"p": vv.Path(way, 9.0)})
    flow = vv.vessel_flow(
        layers, frames=1, speeds={"p": vf.Vessel(100.0, 100.0, (0, 0, 1))}, inflow=False
    )
    flow = replace(flow, frame=0)
    n = 40 + 4 * 8
    turn = (np.arange(n) >= 55)[:, None] * np.array([4.0, 0.0, 9.0])
    errors = ScannerErrors(motion=Motion(turn, turn[:, ::-1])) if moves else None
    scanner = ScannerCondition(3.0, 1, coil_seed=0, errors=errors)

    def added(method):
        """What the blood changes in k-space: tissue at rest differs by the echo that a TR leaves."""
        moving, rest = (
            acquire_volume_phase_contrast(
                layers, scanner, flow=f, matrix=(4, 8, 8), slab_mm=24.0, noise_seed=None, dummies=40, axes=("z",),
                method=method, **SLOWER,
            ).kspace
            for f in (flow, replace(flow, waves_cm_s=0 * flow.waves_cm_s))
        )  # fmt: skip
        return moving - rest

    want = added("played")
    assert float((added("closed") - want).norm() / want.norm()) < 3e-3
