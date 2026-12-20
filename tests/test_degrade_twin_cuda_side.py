"""The planned twin's side outputs on a device batch (``spectramr_io.gpu_twin``) against the host.

Both runs draw natively from the same master seed, so the B0 field (``bg_field``, the same float32
operations as ``bg_apply``) matches the host's to the bicubic/mean rounding the device twin already
holds, and the undersampling mask, a host table, is equal. Runs on a GPU node, skips elsewhere.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (
        gpu.available()
        and torch.cuda.is_available()
        and hasattr(native._native, "gpu_degrade_twin")
    ),
    reason="needs a CUDA device and a --features cuda build",
)

from spectramr.data.plane.project.digital_twin_plan import twin_plan
from spectramr.infrastructure.physics.scanner_presets import M4RAW_03T
from spectramr.infrastructure.physics.scanner_profile import Sequence
from test_degrade_twin import MASTER, SHAPE, make_x
from test_degrade_twin_plan import make_twin

B, C, H, W = SHAPE
SIDE_CHAIN = ("b0_distortion", "b1", "noise", "undersampling")


def _plan(chain, sequence=Sequence.EPI):
    profile = replace(M4RAW_03T, name="side", sequence=sequence)
    return twin_plan(make_twin(chain, scanner_profile=profile), cf=1.0)


def _host(x, stages, levels):
    out = np.empty_like(x)
    side = native._native.degrade_twin_into(x, out, stages, levels, MASTER, side_outputs=True)
    return out, side


@GPU
@pytest.mark.parametrize("sequence", [Sequence.EPI, Sequence.SPIN_ECHO])
def test_side_outputs_match_the_host(sequence):
    from spectramr_io.gpu_twin import degrade_twin

    stages, levels = _plan(SIDE_CHAIN, sequence)
    x = make_x().numpy()
    want_out, want = _host(x, stages, levels)
    out, side = degrade_twin(torch.from_numpy(x).cuda(), stages, levels, MASTER, side_outputs=True)
    scale = max(float(np.abs(want_out).max()), 1.0)
    assert np.abs(out.cpu().numpy() - want_out).max() <= 1e-4 * scale
    for key in ("last_b0_field", "last_pe_shift_field"):
        w = want[key]
        g = side[key].cpu().numpy()
        assert g.shape == w.shape == (B, H, W)
        assert np.abs(g - w).max() <= 1e-5 * max(float(np.abs(w).max()), 1.0), key
    m = side["last_undersampling_mask"].cpu().numpy()
    assert m.shape == (1, 1, H, 1)
    assert np.array_equal(m, want["last_undersampling_mask"])
    assert side["last_elastic_displacement_px"] is None


@GPU
def test_a_stage_that_did_not_fire_is_none_and_the_output_matches_without_side_outputs():
    from spectramr_io.gpu_twin import degrade_twin

    stages, levels = _plan(("b1", "noise"))
    x = torch.from_numpy(make_x().numpy()).cuda()
    out, side = degrade_twin(x, stages, levels, MASTER, side_outputs=True)
    assert all(v is None for v in side.values())
    plain = degrade_twin(x, stages, levels, MASTER)
    assert torch.equal(torch.view_as_real(out), torch.view_as_real(plain))


@GPU
def test_markers_are_refused_by_name_on_the_device():
    from spectramr_io.gpu_twin import degrade_twin

    stages, levels = _plan(("b1", "noise"))
    x = torch.from_numpy(make_x().numpy()).cuda()
    with pytest.raises(NotImplementedError, match="marker embedding"):
        degrade_twin(x, stages, levels, MASTER, markers={"marker_type": "gaussian"})


@GPU
def test_side_outputs_never_sync():
    from spectramr_io.gpu_twin import degrade_twin

    stages, levels = _plan(SIDE_CHAIN)
    x = torch.from_numpy(make_x().numpy()).cuda()
    degrade_twin(x, stages, levels, MASTER, side_outputs=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a, sa = degrade_twin(x, stages, levels, MASTER, side_outputs=True)
        b, sb = degrade_twin(x, stages, levels, MASTER, side_outputs=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(sa["last_b0_field"], sb["last_b0_field"])
    assert torch.equal(torch.view_as_real(a), torch.view_as_real(b))
