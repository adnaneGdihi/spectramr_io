"""The aorta and the arteries of the lungs in one chest: a wall between them in every patient and phase, and the flow of both."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body, divergence
from spectramr_io import aorta_anatomy as aa
from spectramr_io import aorta_disease as ad
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.net_volume import erase, stack_grid
from spectramr_io.vessel_anatomy import SPREAD
from spectramr_io.vessel_net import lumen, solve
from spectramr_io.vessel_volume import vessel_flow

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SEEDS = range(24)
PHASES = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
NAMES = ("thoracic_aorta", "pulmonary_arteries")


@cache
def record(seed, phase=(0.0, 0.0)):
    spec = pt.PatientSpec("thorax", "healthy", seed)
    return pt.render_patient(spec, matrix=16, fov_mm=400.0, field_t=3.0, oversample=1, phase=phase).record


def wall_mm(a, b):
    """The least distance between the surfaces of two nets."""

    def rods(net):
        dense = [(p, *p.dense(2.0)[:2]) for p in net.parts.values()]
        return np.vstack([at for *_, at in dense]), np.concatenate([p.radius_mm * p.scale_at(s) for p, s, _ in dense])

    (p, r), (q, t) = rods(a), rods(b)
    return float((np.linalg.norm(p[:, None] - q, axis=2) - r[:, None] - t).min())


@pytest.mark.parametrize("seed", SEEDS)
def test_a_wall_lies_between_the_two_trees_over_breath_and_beat(seed):
    sex, age = ("male", "female")[seed % 2], (20.0, 45.0, 70.0, 90.0)[seed // 2 % 4]
    for phase in PHASES:
        lungs = aa.pulmonary_net(record(seed, phase), seed)
        net = aa.thoracic_net(record(seed, phase), seed, sex=sex, age=age)
        assert wall_mm(net, lungs) > 4.0
        for severity in (0.0, 0.5, 1.0):
            try:
                sick = ad.diseased_aorta(net, "ascending_aneurysm", severity)
            except ValueError:  # an old aorta is wider than the mildest one
                assert severity == 0.0
                continue
            assert wall_mm(sick.net, lungs) > 2.0


@pytest.mark.parametrize("sex", ["male", "female"])
def test_the_widest_vessels_in_the_smallest_chest_keep_apart_at_every_severity(sex, monkeypatch):
    small = min(range(60), key=lambda s: record(s)["body_size"])
    assert record(small)["body_size"] < 0.945
    monkeypatch.setattr(aa, "_draw", lambda seed, what: lambda mean, sd: mean + SPREAD * sd)
    for phase in PHASES:
        r = record(small, phase)
        lungs = aa.pulmonary_net(r)
        for age in (18.0, 45.0, 90.0):
            net = aa.thoracic_net(r, sex=sex, age=age)
            assert wall_mm(net, lungs) > 4.0
            for name in ("ascending_aneurysm", "dissection_a", "dissection_b", "coarctation"):
                assert wall_mm(ad.diseased_aorta(net, name, 1.0).net, lungs) > 0.5, name


@pytest.mark.parametrize("seed", SEEDS)
def test_the_trunk_and_the_right_artery_run_about_the_ascending_aorta(seed):
    r = {n: np.array(v)[:, :3] for n, v in record(seed)["great_vessels"].items()}
    aorta, trunk, right = r["aorta"], r["pulmonary_trunk"], r["pulmonary_right"]
    # x to the left, y to the back, z up: from in front of the valve of the aorta to the left of it.
    assert trunk[0, 1] < aorta[0, 1] - 15 and (trunk[:, 0] > aorta[:5, 0].max() + 15).all()
    up = aorta[: aorta[:, 2].argmax()]
    crossing = right[np.abs(right[:, 0] - up[3:5, 0].mean()).argmin()]
    level = up[np.abs(up[:, 2] - crossing[2]).argmin()]
    assert crossing[1] > level[1] + 20 and crossing[2] < aorta[:, 2].max() - 30
    joined = [r[n][0] for n in ("pulmonary_left", "pulmonary_right")]
    assert np.allclose(joined, trunk[-1])


def nets(r, seed, disease=None):
    net = aa.thoracic_net(r, seed, rr_ms=900.0)
    if disease:
        net = ad.diseased_aorta(net, disease, 0.8).net
    return dict(zip(NAMES, (net, aa.pulmonary_net(r, seed)), strict=True))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("seed", "disease"), [(3, None), (5, "ascending_aneurysm")])
def test_both_flow_at_once_as_each_does_alone(seed, disease, device):
    layers = body(seed=seed, device=device)
    both = nets(layers[0].record, seed, disease)
    speeds = {n: aa.aortic_speeds(net) for n, net in both.items()}
    painted = aa.paint_in_chest(layers, both)
    flow = vessel_flow(painted, speeds=speeds, profile="plug", frames=24)
    assert len(flow.cells.unique()) == len(flow.cells)
    rate, start = [], 0
    for name, net in both.items():
        alone = aa.paint_in_chest(layers, {name: net})
        own = vessel_flow(alone, speeds={name: speeds[name]}, profile="plug", frames=24)
        part = slice(start, start + len(own.cells))
        start += len(own.cells)
        assert torch.equal(flow.cells[part], own.cells) and torch.equal(flow.unit[:, part], own.unit)
        waves = flow.waves_cm_s[flow.vessel[part].cpu().numpy()]
        assert np.array_equal(waves, own.waves_cm_s[own.vessel.cpu().numpy()])
        # What passes a section 40 mm behind the valve over the beat: mm2 times cm/s into l/min.
        grid = stack_grid(layers)
        cells = lumen(net, grid, device)
        index = grid.flat(cells.at)
        near = ((cells.part == 0) & (cells.along_mm > 25) & (cells.along_mm < 35))[index >= 0]
        assert torch.equal(index[index >= 0], own.cells)
        line, _, tangent = net.parts[net.reference].dense(0.5)
        at = np.searchsorted(line, cells.along_mm[index >= 0][near].cpu().numpy())
        way = torch.as_tensor(tangent[at], device=device).T
        along = (own.unit[:, near].double() * way).sum(0).cpu().numpy()
        rate.append((along @ waves[near.cpu().numpy()]).mean() * 2.5**3 / 10.0 * 6e-4)
        solved = solve(net, grid, device, profile="plug", name=name)
        inside = solved.cells.along_mm > 8
        for i, p in enumerate(net.parts.values()):
            inside &= (solved.cells.part != i) | (solved.cells.along_mm < p.places_mm[-1] - 8)
        assert float(divergence(solved)[inside].abs().max()) < 1e-8
    assert start == len(flow.cells)
    # Left and right heart carry the same.
    assert rate == pytest.approx([aa.OUTPUT_L_MIN] * 2, rel=0.03)


def test_one_after_the_other_is_both_at_once():
    layers = body(seed=3)
    both = nets(layers[0].record, 3)
    blood = layers[0].label_names.index("blood")
    want = torch.stack([m.labels == blood for m in aa.paint_in_chest(layers, both)])
    for order in (NAMES, NAMES[::-1]):
        now = layers
        for name in order:
            now = aa.paint_in_chest(now, {name: both[name]})
        assert torch.equal(torch.stack([m.labels == blood for m in now]), want)
        assert list(now[0].record["vessel_nets"]) == list(order)


def test_two_nets_that_meet_are_refused_by_their_names():
    layers = body(seed=3)
    both = nets(layers[0].record, 3)
    lungs = both["pulmonary_arteries"]
    trunk = lungs.parts["pulmonary_trunk"]
    wide = type(lungs)({**lungs.parts, "pulmonary_trunk": aa.wider(trunk, 14.0)}, outflow=lungs.outflow)
    why = "'pulmonary_arteries' runs into 'thoracic_aorta'"
    with pytest.raises(ValueError, match=why):
        aa.paint_in_chest(layers, {**both, "pulmonary_arteries": wide})
    with pytest.raises(ValueError, match=why):
        aa.paint_in_chest(aa.paint_in_chest(layers, {NAMES[0]: both[NAMES[0]]}), {"pulmonary_arteries": wide})


def test_a_sick_aorta_flows_beside_the_arteries_of_the_lungs():
    layers = body(seed=3)
    both = nets(layers[0].record, 3)
    sick = ad.diseased_aorta(both["thoracic_aorta"], "bicuspid_valve", 0.8)
    painted = aa.paint_in_chest(ad.paint_aorta(layers, sick), {"pulmonary_arteries": both["pulmonary_arteries"]})
    beat = aa.aortic_speeds(sick.net)
    with pytest.raises(ValueError, match="pulmonary_arteries"):
        ad.aorta_flow(painted, sick, beat)
    lungs = aa.aortic_speeds(both["pulmonary_arteries"])
    flow = ad.aorta_flow(painted, sick, beat, speeds={"pulmonary_arteries": lungs})
    assert set(flow.record["nets"]) == set(NAMES)


def test_a_few_cells_in_the_middle_of_blood_take_the_nearest_tissue():
    layer = body(step=5.0, slices=3)[1]
    blood = layer.label_names.index("blood")
    labels = layer.labels.clone()
    labels[30:50, 30:50] = blood
    gone = torch.zeros_like(labels, dtype=torch.bool)
    gone[38, 38:40] = True
    (out,) = erase((replace(layer, labels=labels),), gone[None])
    assert (out.labels[gone] != blood).all()
    assert torch.equal(out.labels[~gone], labels[~gone])
