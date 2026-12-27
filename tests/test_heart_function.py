"""The work of a heart: the wall an infarct leaves, the ejection fraction and the truth that goes with them,
counted on rendered cells."""

import math

import pytest
import torch
from _patient import label
from spectramr_io.heart_function import WALL_MOTION, HeartFunction, stroke_share, ventricle_truth
from spectramr_io.lesion_carry import cell_positions, rest_points
from spectramr_io.patient_motion import blood_outflow
from spectramr_io.patient_twin import PatientSpec, render_patient, render_phases
from spectramr_io.patient_volume import render_volume
from test_scanner_closed import devices

FINE = {"field_t": 1.5, "fov_mm": 360.0, "matrix": 512}
ENDS = [(0.0, 0.0), (0.0, 1.0)]


def healthy(seed=4, **options):
    return PatientSpec("heart", "healthy", seed, heart=HeartFunction(**options))


def infarct(motion="graded", stage="acute", severity=0.8, seed=4, **options):
    function = HeartFunction(wall_motion=motion, **options)
    return PatientSpec("heart", "infarct", seed, stage=stage, severity=severity, heart=function)


def ends(spec, **kw):
    return render_phases(spec, ENDS, **{**FINE, **kw})


def angles(maps):
    """The angle of every cell seen from the ventricle's centre."""
    cx, cy, _ = maps.record["lv_centre_mm"]
    n, os = maps.pd.shape[0], maps.oversample
    x = cell_positions(n, maps.fov_mm[1], os, maps.pd) - cx
    y = cell_positions(n, maps.fov_mm[0], os, maps.pd)[:, None] - cy
    return torch.atan2(*torch.broadcast_tensors(y, x))


def thickness(maps, at, width=0.2):
    """Mean thickness of the wall and radius of the cavity in a sector of ``width`` rad, from the
    areas counted in it."""
    truth, turn = ventricle_truth(maps), 2 * math.pi
    ray = (torch.remainder(angles(maps) - at + math.pi, turn) - math.pi).abs() <= width / 2
    cell = (maps.fov_mm[0] / maps.pd.shape[0]) ** 2
    radius = [
        math.sqrt(2 * float((ray & m).sum()) * cell / width)
        for m in (truth["cavity"], truth["cavity"] | truth["wall"])
    ]
    return radius[1] - radius[0], radius[0]


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("spec", [healthy(), infarct(-0.25), infarct(0.0, "chronic")])
def test_the_truth_lies_on_what_is_drawn(spec, device):
    for maps in ends(spec, device=device):
        truth = ventricle_truth(maps)
        muscle = sum(
            maps.labels == maps.label_names.index(n)
            for n in ("myocardium", "infarct", "infarct_oedema")
        ).bool()
        # Float32 radii here, float64 in the renderer: a cell on the edge may differ.
        assert int((~muscle & truth["wall"]).sum()) <= 4
        # Two papillary muscles of radius 4.5 mm stand in the cavity.
        cell = (maps.fov_mm[0] / maps.pd.shape[0]) ** 2
        inside = truth["cavity"]
        assert float((muscle & inside).sum()) * cell == pytest.approx(
            2 * math.pi * 4.5**2, rel=0.03
        )
        blood = maps.labels == maps.label_names.index("blood")
        assert bool((blood | muscle)[inside].all())
        assert float(inside.sum()) * cell == pytest.approx(truth["area_mm2"], rel=0.005)


@pytest.mark.parametrize("device", devices())
def test_a_healthy_heart_with_the_option_is_the_heart_without_it(device):
    """In the plane of its centre; towards its ends the ventricle now shortens."""
    plain = PatientSpec("heart", "healthy", 4)
    for one, two in zip(ends(plain, device=device), ends(healthy(), device=device), strict=True):
        assert float((one.labels != two.labels).float().mean()) < 1e-5
        assert one.record["lv_radii_mm"] == pytest.approx(two.record["lv_radii_mm"], abs=1e-9)


def test_the_ejection_fraction_is_that_of_the_stack():
    kw = {"matrix": 128, "fov_mm": 360.0, "slices": 65, "slice_mm": 2.0, "field_t": 1.5}
    for spec, want in (
        (healthy(), 0.639),
        (healthy(ejection_fraction=0.30, cavity=1.1), 0.30),
        (infarct("akinetic", ejection_fraction=0.45), 0.45),
    ):
        volume, muscle = [], []
        for phase in ENDS:
            stack = [ventricle_truth(m) for m in render_volume(spec, phase=phase, **kw)]
            cell = (360.0 / 256) ** 2 * 2.0 * 1e-3
            volume.append(sum(float(t["cavity"].sum()) for t in stack) * cell)
            muscle.append(sum(float(t["wall"].sum()) for t in stack) * cell)
            assert volume[-1] == pytest.approx(stack[0]["volume_ml"], rel=0.01)
        found = 1 - volume[1] / volume[0]
        assert found == pytest.approx(stack[0]["ejection_fraction"], abs=0.006)
        assert found == pytest.approx(want, abs=0.006)
        assert muscle[1] == pytest.approx(muscle[0], rel=0.03), "the wall is neither made nor lost"


def test_a_heart_that_ejects_less_has_slower_blood():
    """A wide ventricle keeps its stroke volume at half the ejection fraction."""
    share = {}
    for name, spec in (
        ("plain", PatientSpec("heart", "healthy", 4)),
        ("healthy", healthy()),
        ("weak", healthy(ejection_fraction=0.32)),
        ("dilated", healthy(ejection_fraction=0.32, cavity=1.26)),
        ("infarct", infarct("akinetic")),
    ):
        maps = ends(spec)[0]
        share[name] = stroke_share(maps)
        drawn = blood_outflow(maps, 30.0).record["blood"]["velocity_cm_s"]
        assert drawn == pytest.approx(share[name] * share.setdefault("speed", drawn))
        given = blood_outflow(maps, 30.0, velocity_cm_s=20.0).record["blood"]
        assert given["velocity_cm_s"] == 20.0
    healthy_part = 1 - 0.64**2 / 1.136
    assert share["plain"] == share["healthy"] == 1.0
    assert share["weak"] == pytest.approx(0.32 / healthy_part)
    assert share["dilated"] == pytest.approx(1.26**3 * 0.32 / healthy_part)
    assert 0.98 < share["dilated"] < 1.02 and share["infarct"] < 0.75


def test_an_infarct_moves_as_its_name_says_and_the_rest_as_before():
    whole = ends(infarct("normal"))
    mid = whole[0].record["heart"]["window"][0]
    normal, other = ([thickness(m, a) for m in whole] for a in (mid, mid + math.pi))
    grown = {}
    for name in WALL_MOTION:
        maps = ends(infarct(name))
        (was, wide), (now, small) = (thickness(m, mid) for m in maps)
        grown[name] = now / was - 1
        assert [thickness(m, mid + math.pi) for m in maps] == other
        assert was == pytest.approx(normal[0][0], rel=1e-6), "at rest the wall is the same"
        if name == "akinetic":
            assert small == pytest.approx(wide, rel=0.01)
        if name == "dyskinetic":
            assert small > 1.05 * wide
    assert grown["normal"] > 0.4 > grown["hypokinetic"] > 0.1
    assert grown["akinetic"] == pytest.approx(0, abs=0.01)
    assert grown["dyskinetic"] < -0.05


def test_depth_grades_the_motion_and_a_scar_is_thin():
    motion = [ends(infarct(severity=s))[0].record["heart"]["wall_motion"] for s in (0.01, 0.5, 1.0)]
    assert motion == pytest.approx([0.495, 0.25, 0.0])
    scar = ends(infarct("akinetic", "chronic", scar_thickness=0.5))[0]
    mid = scar.record["heart"]["window"][0]
    assert thickness(scar, mid)[0] == pytest.approx(
        0.5 * thickness(scar, mid + math.pi)[0], rel=0.03
    )
    lesion, truth = torch.as_tensor(label(scar, "infarct")), ventricle_truth(scar)
    assert not (lesion & ~truth["wall"] & ~truth["cavity"]).any()
    # What lies in the cavity is a papillary muscle on the infarcted side.
    cell = (360.0 / scar.pd.shape[0]) ** 2
    assert float((lesion & truth["cavity"]).sum()) * cell < math.pi * 4.5**2 * 1.03


def test_the_strain_is_smooth_and_that_of_points_followed_back_to_rest():
    maps = ends(infarct("akinetic"))
    now = ventricle_truth(maps[1])
    wall = now["wall"]
    for name in ("thickening", "circumferential"):
        value = now[name]
        step = (value[1:] - value[:-1])[wall[1:] & wall[:-1]].abs()
        assert 0 < float(step.max()) < 0.05, "no jump from a cell to the next"
        assert not value[~wall].any()
    n = maps[1].pd.shape[0]
    x = cell_positions(n, 360.0, 2, maps[1].pd)
    here = torch.zeros_like(maps[1].pd)
    was = rest_points(maps[0].record, maps[1].record, x[None], x[:, None], here)
    centre = maps[0].record["lv_centre_mm"]
    r0 = torch.hypot(was[0] - centre[0], was[1] - centre[1])
    r1 = torch.hypot(x[None] - centre[0], x[:, None] - centre[1])
    strain = (r1 / r0 - 1)[wall]
    torch.testing.assert_close(now["circumferential"][wall], strain, atol=1e-3, rtol=0)


def test_a_range_is_drawn_from_the_seed_and_changes_nothing_else():
    drawn = [
        render_patient(healthy(s, ejection_fraction=(0.2, 0.7)), **FINE).record for s in range(12)
    ]
    found = [r["heart"]["ejection_fraction"] for r in drawn]
    assert min(found) >= 0.2 and max(found) <= 0.7 and max(found) - min(found) > 0.25
    plain = render_patient(PatientSpec("heart", "healthy", 3), **FINE).record
    assert plain["lv_radii_mm"] == pytest.approx(drawn[3]["lv_radii_mm"])


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: healthy(ejection_fraction=0.99), "ejection_fraction"),
        (lambda: healthy(ejection_fraction=(0.5, 0.4)), "ejection_fraction"),
        (lambda: infarct("dyskinetic", ejection_fraction=0.85), "beyond this ventricle"),
        (lambda: healthy(cavity=3.0), "cavity"),
        (lambda: infarct("floppy"), "floppy"),
        (lambda: infarct(2.0), "wall_motion"),
        (lambda: healthy(wall_motion="akinetic"), "those of an infarct"),
        (lambda: PatientSpec("knee", "healthy", 1, heart=HeartFunction()), "option of a heart"),
    ],
)
def test_impossible_hearts_are_refused(build, message):
    with pytest.raises(ValueError, match=message):
        render_patient(build(), **{**FINE, "matrix": 128})


def test_the_truth_needs_the_option():
    with pytest.raises(ValueError, match="HeartFunction"):
        ventricle_truth(render_patient(PatientSpec("heart", "healthy", 1), **FINE))
