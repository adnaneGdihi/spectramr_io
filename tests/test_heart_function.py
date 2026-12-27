"""The work of a heart: the wall an infarct leaves, the ejection fraction and the truth that goes with them,
counted on rendered cells."""

import math

import pytest
import torch
from _patient import label
from spectramr_io.heart_function import (
    WALL_MOTION,
    HeartFunction,
    stroke_share,
    ventricle_truth,
    wall_radii,
)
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
    """The left ventricle in the plane of its centre; towards its ends it now shortens, and the right one ejects
    what the left one does (``test_right_ventricle``)."""
    plain = PatientSpec("heart", "healthy", 4)
    for one, two in zip(ends(plain, device=device), ends(healthy(), device=device), strict=True):
        truth = ventricle_truth(two)
        within = truth["cavity"] | truth["wall"]
        assert float((one.labels != two.labels)[within].float().mean()) < 1e-4
        assert torch.equal(one.labels == 0, two.labels == 0)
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


def test_the_strain_is_that_of_short_lines_of_tissue_followed_back_to_rest():
    """Two points beside each cell, on its share of the wall: their distance now over that at rest."""
    for motion in ("normal", "akinetic", "dyskinetic"):
        maps = ends(infarct(motion))
        now, heart = ventricle_truth(maps[1]), maps[1].record["heart"]
        for name in ("thickening", "circumferential"):
            assert not now[name][~now["wall"]].any()
        cell = now["wall"].nonzero()[::97]
        at = angles(maps[1])[cell[:, 0], cell[:, 1]].double()
        cx, cy, cz = maps[1].record["lv_centre_mm"]
        dz = maps[1].record["slice_z_mm"] - cz
        x = cell_positions(maps[1].pd.shape[0], 360.0, 2, maps[1].pd).double()
        r = torch.hypot(x[cell[:, 1]] - cx, x[cell[:, 0]] - cy)
        inner, outer = wall_radii(heart, "now", at, dz)
        share, points = (r - inner) / (outer - inner), []
        for step in (-1e-4, 1e-4):
            inner, outer = wall_radii(heart, "now", at + step, dz)
            radius = inner + share * (outer - inner)
            points.append((cx + radius * torch.cos(at + step), cy + radius * torch.sin(at + step)))
        z = torch.zeros_like(at)
        was = [rest_points(maps[0].record, maps[1].record, u, v, z) for u, v in points]
        long, before = (torch.hypot(a[0] - b[0], a[1] - b[1]) for a, b in (points, was))
        got = now["circumferential"][cell[:, 0], cell[:, 1]].double()
        torch.testing.assert_close(got, long / before - 1, atol=2e-3, rtol=0)
        # On the border the wall runs outwards, and its lines are longer than those of a circle.
        assert (float(got.max()) > 0.4) == (motion != "normal")


@pytest.mark.parametrize("motion", ["akinetic", "dyskinetic"])
def test_an_infarct_moves_alike_at_every_height_and_not_beyond_itself(motion):
    kw = {**FINE, "matrix": 256, "slices": 9, "slice_mm": 6.0}
    spec = infarct(motion, severity=1.0)
    rest, now = (render_volume(spec, phase=p, **kw) for p in ENDS)
    mid = rest[0].record["heart"]["window"][0]
    high = rest[0].record["heart"]["reach_mm"][0]
    seen = 0
    for a, b in zip(rest, now, strict=True):
        if abs(a.record["slice_z_mm"] - a.record["lv_centre_mm"][2]) > high:
            continue
        (was, wide), (thick, small) = thickness(a, mid), thickness(b, mid)
        seen += 1
        if motion == "akinetic":
            assert small == pytest.approx(wide, rel=0.02) and thick == pytest.approx(was, rel=0.05)
        else:
            assert small > 1.05 * wide and thick < 0.97 * was
    assert seen >= 7


def test_a_small_infarct_costs_little_and_leaves_the_wall_beside_it():
    share = {}
    for severity in (0.01, 1.0):
        spec = infarct("akinetic", "chronic", severity=severity)
        stack = render_volume(spec, **{**FINE, "matrix": 256, "slices": 15, "slice_mm": 6.0})
        heart = stack[0].record["heart"]
        share[severity] = heart["ejection_fraction"]
        mid, (high, border) = heart["window"][0], heart["reach_mm"]
        for maps in stack:
            dz = abs(maps.record["slice_z_mm"] - maps.record["lv_centre_mm"][2])
            held = bool((torch.as_tensor(label(maps, "infarct"))).any())
            # A scar's own wall is thin; on the thicker one of the border it goes on a little.
            assert held <= (dz <= high + 0.5 * border), "the label ends where the region does"
            if high + border < dz < 40:
                assert thickness(maps, mid)[0] == pytest.approx(
                    thickness(maps, mid + math.pi)[0], rel=0.05
                )
    assert share[0.01] > 0.54 and share[1.0] < 0.46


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
