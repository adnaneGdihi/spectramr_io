"""The nets of the thoracic aorta, the whole aorta and the arteries of the lungs: sizes, shares, one lumen, and where they lie."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body, divergence, through
from scipy import ndimage
from spectramr_io import aorta_anatomy as aa
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.net_volume import stack_grid
from spectramr_io.vessel_net import Grid, lumen, solve
from spectramr_io.vessel_volume import vessel_flow

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
#: A block that holds the arch, cells of 2.5 mm.
ARCH = Grid((60, 44, 44), (-55.0, -45.0, 10.0), (2.5, 2.5, 2.5))


def record(seed=1):
    return body(seed=seed, step=5.0, slices=3)[0].record


@pytest.mark.parametrize("sex", ["male", "female"])
def test_the_calibres_are_those_of_the_table(sex):
    net = aa.thoracic_net(record(), sex=sex)
    path, mark = net.parts["aorta"], aa.landmarks_mm(net.parts["aorta"])
    wide = lambda s: 2 * path.radius_mm * float(path.scale_at(s))  # noqa: E731
    table = {n: float(np.interp(45.0, aa.AGES, mean)) for n, (mean, _) in aa.CALIBRES[sex].items()}
    table["junction"] = aa.JUNCTION[sex] * table["ascending"]
    assert wide(0.0) == pytest.approx(table["ring"], abs=0.1)
    assert wide(mark["junction"]) == pytest.approx(table["junction"], abs=0.3)
    assert max(wide(s) for s in np.linspace(0, mark["junction"], 50)) == pytest.approx(table["sinuses"], abs=0.3)
    assert wide(mark["ascending"]) == pytest.approx(table["ascending"], abs=0.2)
    assert wide(mark["isthmus"] + 25) == pytest.approx(table["descending"], abs=0.2)
    assert wide(mark["isthmus"] + 220) == pytest.approx(table["diaphragm"], abs=0.2)
    old = aa.thoracic_net(record(), sex=sex, age=65.0).parts["aorta"]
    assert 2 * old.radius_mm == pytest.approx(aa.CALIBRES[sex]["ascending"][0][-1], abs=1e-6)


def test_a_seed_gives_one_aorta():
    a, b, c = (aa.thoracic_net(record(), s, rr_ms=900.0).record() for s in (3, 3, 4))
    assert a == b != c


@pytest.mark.parametrize("device", DEVICES)
def test_every_section_carries_its_share_and_no_cell_loses_blood(device):
    net = aa.thoracic_net(record())
    flow = solve(net, ARCH, device, profile="plug")
    path, mark = net.parts["aorta"], aa.landmarks_mm(net.parts["aorta"])
    ends = {a: at for a, _, b, at in net.joins() if b == "aorta"}
    places = [10, 25, 40, 70, mark["isthmus"] + 5, 200, 300, path.places_mm[-1] - 15]
    lost = sum(v for n, v in aa.SHARES.items() if n != "aorta") / sum(aa.SHARES.values())
    want = [1.0 if s < min(ends.values()) else 1.0 - lost for s in places]
    np.testing.assert_allclose(through(flow, "aorta", places), want, atol=1e-6)
    a = flow.cells.along_mm
    inside = ((flow.cells.part > 0) & (a < 30)) | ((flow.cells.part == 0) & (a > 8) & (a < path.places_mm[-1] - 8))
    assert float(divergence(flow)[inside].abs().max()) < 1e-8


def test_the_arch_is_one_lumen_from_wall_to_wall():
    net = aa.thoracic_net(record())
    cells = lumen(net, ARCH, "cpu")
    at = (cells.at - cells.at.amin(0)).numpy()
    block = np.zeros(at.max(0) + 1, dtype=bool)
    block[tuple(at.T)] = True
    assert ndimage.label(block)[1] == 1
    # The section, from the cells between two places a cell apart, is that of the table all along.
    path, own = net.parts["aorta"], cells.part == 0
    for s in np.arange(15.0, 400.0, 20.0):
        near = own & ((cells.along_mm - s).abs() < 5.0)
        if min(abs(s - at) for _, _, b, at in net.joins() if b == "aorta") < 15:
            continue
        area = int(near.sum()) * 2.5**3 / 10.0
        assert area == pytest.approx(math.pi * (path.radius_mm * float(path.scale_at(s))) ** 2, rel=0.12), s


def test_the_whole_aorta_runs_from_the_valve_to_the_legs():
    net = aa.whole_aorta_net(record(), 2, rr_ms=900.0)
    assert list(net.inflow) == ["aorta"]
    assert {"iliac_left", "iliac_right", "renal_left", "coeliac", "carotid_left"} <= set(net.outflow)
    assert net.outflow["brachiocephalic"] == pytest.approx(16.0 / 99.3)
    organs = [n for n in net.outflow if n.split("_")[0] in ("iliac", "renal", "coeliac", "mesenteric")]
    assert sum(net.outflow[n] for n in organs) == pytest.approx(67.0 / 99.3)
    z = net.parts["aorta"].points_mm[:, 2]
    assert z.max() > 100 and z[-1] < -250
    flow = solve(net, Grid((8, 8, 8), (0.0, 0.0, 0.0), (2.4, 2.4, 2.4)), "cpu", profile="plug")
    np.testing.assert_allclose(sum(flow.carried()[n] for n in net.outflow), 1.0, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_the_painted_aorta_carries_the_output_of_the_heart(device):
    painted = aa.add_thoracic_aorta(body(step=3.0, slices=101, device=device), rr_ms=900.0)
    net = painted[0].record["vessel_nets"]["thoracic_aorta"]
    beat = aa.aortic_speeds(net, output_l_min=5.0)
    flow = vessel_flow(painted, frames=20, profile="plug", speeds={"thoracic_aorta": beat})
    assert 33 < beat.systolic_cm_s < 74  # 53.6 +- 10.2 in men of 40 to 49 years, test_aorta_published
    # Through a slice below the arch, 60 mm above the reference: up in the ascending and down in the descending aorta.
    layer = flow.cells // painted[0].pd.numel()
    size = stack_grid(painted).size_mm
    up = flow.unit[2].double() * torch.as_tensor(flow.waves_cm_s.mean(1), device=flow.unit.device)[flow.vessel]
    here = layer == 50 + 20
    litres = float(up[here].clamp_min(0).sum()) * size[0] * size[1] * 10 * 60 / 1e6
    assert litres == pytest.approx(5.0, rel=0.03)
    assert flow.record["nets"]["thoracic_aorta"]["pulse"]["speed_m_s"] == 7.2


def test_the_arteries_of_the_lungs_share_the_output():
    layers = body(step=3.0, slices=101)
    painted = aa.add_pulmonary_arteries(layers, seed=1)
    net = painted[0].record["vessel_nets"]["pulmonary_arteries"]
    flow = solve(net, stack_grid(painted), "cpu", profile="plug")
    for side, share in (("right", 0.54), ("left", 0.46)):
        name = f"pulmonary_{side}"
        assert through(flow, name, [20.0])[0] == pytest.approx(share, abs=1e-6)
        assert sum(v for n, v in flow.ends.items() if n.startswith(name)) == pytest.approx(share, abs=1e-9)
    names = Counter(painted[0].label_names[i] for m in painted for i in m.labels.unique().tolist())
    assert names["blood"] and names["lung"]


def test_what_has_no_aorta_is_refused():
    with pytest.raises(ValueError, match="needs the record of a thorax"):
        aa.thoracic_net({"anatomy": "abdomen"})
    with pytest.raises(ValueError, match="sex 'x'"):
        aa.thoracic_net(record(), sex="x")
    with pytest.raises(ValueError, match="adults"):
        aa.thoracic_net(record(), age=7)
    painted = aa.add_thoracic_aorta(body(step=3.0, slices=101), rr_ms=900.0)
    from spectramr_io.vessel_wall import Walls

    with pytest.raises(ValueError, match="leave out walls"):
        vessel_flow(
            painted, walls=Walls(),
            speeds={"thoracic_aorta": aa.aortic_speeds(painted[0].record["vessel_nets"]["thoracic_aorta"])},
        )  # fmt: skip
    assert pt.PatientSpec("thorax", "healthy", 1).anatomy == "thorax"
