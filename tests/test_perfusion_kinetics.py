"""The kinetic model against a step-by-step integration of the Bloch equation it solves, and against the
consensus formula where all blood has arrived."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io import tissue_flow as tf
from spectramr_io.patient_volume import render_volume
from spectramr_io.perfusion_kinetics import LABELS, TRANSIT, Labelling, asl_series
from spectramr_io.tissue_ops import tissue_mask


def brain(device="cpu"):
    return render(pt.PatientSpec("brain", "healthy", 3), device=device)


def integrated(kind, t, tau, late, t1, t1b, cbf, alpha):
    """``dM/dt = 2 alpha f / lambda * arrived(t) - M (1/T1 + f/lambda)`` in small steps."""
    f, n = cbf / 6000.0, 200000
    dt, rate, m = t / n, 1 / t1 + f / 0.9, 0.0
    for i in range(n):
        s = (i + 0.5) * dt
        inside = late < s < late + tau
        # The blood that arrives at s was labelled at s - late, or by one pulse at 0.
        age = late if kind == "pseudo_continuous" else s
        arriving = 2 * alpha * f / 0.9 * math.exp(-age / t1b) if inside else 0.0
        m += dt * (arriving - m * rate)
    return m


@pytest.mark.parametrize("kind", sorted(LABELS))
@pytest.mark.parametrize("t1", [0.832, 1.65, 1.6500001, 4.0])
def test_the_model_is_the_solution_of_its_equation(kind, t1):
    label = Labelling(kind=kind, label_s=0.8)
    late, cbf = torch.tensor(1.1, dtype=torch.float64), torch.tensor(60.0, dtype=torch.float64)
    start = 0.8 if kind == "pseudo_continuous" else 0.0
    for t in (0.9, 1.5, 3.0):
        got = float(label.share(t - start, cbf, late, torch.tensor(t1, dtype=torch.float64), 1.65))
        want = integrated(kind, t, 0.8, 1.1, t1, 1.65, 60.0, LABELS[kind][1])
        assert got == pytest.approx(want, abs=1e-7, rel=1e-4), (kind, t)
    single = [torch.tensor(v, dtype=torch.float32) for v in (60.0, 1.1, 1.6512)]
    double = [torch.tensor(v, dtype=torch.float64) for v in (60.0, 1.1, 1.6512)]
    a, b = (float(label.share(2.0, *v, 1.65)) for v in (single, double))
    assert a == pytest.approx(b, rel=1e-5)
    assert float(label.share(0.2, cbf, late, torch.tensor(t1), 1.65)) == 0.0


def test_blood_that_has_arrived_is_the_consensus_formula():
    """With no delay and the T1 of blood in the tissue the two models are one."""
    maps = brain()
    flat = replace(maps, t1_ms=torch.full_like(maps.t1_ms, 1650.0))
    out = asl_series(flat, Labelling((2.0,)), transit_s=0.0)
    grey = tissue_mask(maps, "cortical_grey")
    control, label = out.pairs[0]
    share = ((control.pd - label.pd) / control.pd)[grey].double()
    want = tf.asl_difference(60.0, 3.0, 1.8, 2.0)
    # The kinetic model also lets the label flow out again: f / lambda of 0.011 1/s.
    assert float(share.mean()) == pytest.approx(want, rel=0.04)
    assert float(share.mean()) < want


def test_several_delays_show_the_transit_time():
    maps = brain()
    out = asl_series(maps, Labelling((0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0), label_s=1.0))
    grey, white = (tissue_mask(maps, n) for n in ("cortical_grey", "white_matter"))
    share = torch.stack([((c.pd - s.pd) / c.pd.clamp_min(1e-6)) for c, s in out.pairs])
    # Nothing arrives before the transit time: 1.0 s after the start grey matter is dark.
    assert float(share[0].abs().max()) == 0.0
    assert float(share[1, grey].min()) > 0 and float(share[1, white].abs().max()) == 0.0
    assert torch.unique(out.transit_s[grey]).item() == pytest.approx(TRANSIT["cortical_grey"])
    assert torch.unique(out.cbf[white]).item() == pytest.approx(tf.CBF["white_matter"])
    assert out.record["simulated"] == "SIMULATED"
    assert "10.1016/j.neuroimage.2021.117807" in out.record["transit_s"]["cortical_grey"]
    assert out.pairs[2][1].record["asl"]["delay_s"] == 1.0


def test_no_flow_is_the_object_and_volumes_come_back():
    stack = render_volume(pt.PatientSpec("brain", "healthy", 0), matrix=32, fov_mm=224,
                          slices=3, slice_mm=4.0, field_t=3.0)  # fmt: skip
    out = asl_series(stack, Labelling((1.5,), kind="pulsed", label_s=0.7), cbf=0.0)
    label = out.pairs[0][1]
    assert len(label) == 3 and out.cbf.shape == (3, 64, 64)
    assert all(torch.equal(a.pd, b.pd) for a, b in zip(stack, label, strict=True))
    changed = asl_series(stack, Labelling((1.5,)), transit_s={"white_matter": 0.0})
    white = torch.stack([tissue_mask(m, "white_matter") for m in stack])
    assert float(changed.transit_s[white].max()) == 0.0


def test_a_tissue_without_flow_needs_no_transit_time():
    maps = render(pt.PatientSpec("abdomen", "healthy", 3))
    flows = dict.fromkeys(maps.label_names, 0.0) | {"liver": 100.0}
    with pytest.raises(ValueError, match=r"transit_s has no value for \['liver'\]"):
        asl_series(maps, cbf=flows)
    with pytest.raises(ValueError, match=r"transit_s has no value for \['liver', 'spleen'\]"):
        asl_series(maps, cbf=flows | {"spleen": 1.0})
    liver = tissue_mask(maps, "liver")
    everywhere = dict.fromkeys(maps.label_names, 0.3) | {"liver": 1.0}
    for kind in LABELS:
        label = Labelling((0.5, 1.5), kind=kind)
        out = asl_series(maps, label, cbf=flows, transit_s={"liver": 1.0})
        given = asl_series(maps, label, cbf=flows, transit_s=everywhere)
        assert float(out.transit_s[~liver].abs().max()) == 0.0
        for (control, x), (_, y) in zip(out.pairs, given.pairs, strict=True):
            assert torch.equal(x.pd, y.pd) and torch.equal(x.pd[~liver], control.pd[~liver])
        assert (x.pd < control.pd)[liver & (control.pd > 0)].all()


def test_refusals():
    with pytest.raises(ValueError, match="kind is one of"):
        Labelling(kind="velocity")
    for name, value in {"delays_s": (-1.0,), "label_s": 0.0, "efficiency": 1.5}.items():
        with pytest.raises(ValueError, match=name):
            replace(Labelling(), **{name: value})
    maps = brain()
    with pytest.raises(ValueError, match="blood T1"):
        asl_series(replace(maps, field_t=7.0))
    with pytest.raises(ValueError, match="no tissues"):
        asl_series(maps, cbf={"grey": 3.0})
    with pytest.raises(ValueError, match="negative"):
        asl_series(maps, transit_s=-1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    for kind in LABELS:
        a, b = (asl_series(brain(d), Labelling((1.0, 2.0), kind=kind)) for d in ("cpu", "cuda"))
        for (_, x), (_, y) in zip(a.pairs, b.pairs, strict=True):
            assert y.pd.is_cuda
            torch.testing.assert_close(x.pd, y.pd.cpu())
