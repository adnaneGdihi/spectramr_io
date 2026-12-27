"""Stacks and Slabs: growth that is uniform in z against the slice, diffusion through z against
2Dt, the volume a displacement keeps, and lesions that are one body."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import lesion_insert as li
from spectramr_io import patient_course as pc
from spectramr_io import patient_treatments as tr
from spectramr_io import patient_twin as pt
from spectramr_io import tissue_micro as tm
from spectramr_io import tissue_ops as ops
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_maps import Slab, slab
from spectramr_io.tumour_growth import GrowthParams, grow_tumour


def stack(slices=9, slice_mm=4.0, matrix=64, device="cpu", seed=0):
    spec = pt.PatientSpec("brain", "healthy", seed)
    return render_volume(spec, matrix=matrix, fov_mm=224, slices=slices, slice_mm=slice_mm,
                         field_t=3.0, device=device)  # fmt: skip


def column(flat, depth, dz):
    tensors = {n: getattr(flat, n).expand(depth, *flat.pd.shape).clone() for n in ops.MAP_NAMES}
    return replace(flat, slice_mm=dz, **tensors)


def occupied(layers, threshold=0.5):
    return [i for i, m in enumerate(layers) if bool((m.lesion >= threshold).any())]


def one_body(layers):
    """Occupied layers are consecutive and each overlaps the next."""
    at = occupied(layers)
    assert at == list(range(at[0], at[-1] + 1)), at
    for i in at[:-1]:
        assert bool(((layers[i].lesion >= 0.5) & (layers[i + 1].lesion >= 0.5)).any()), i
    return at


@pytest.mark.parametrize("dz", [5.0, 0.5])
def test_growth_that_is_uniform_in_z_is_the_growth_of_the_slice_bit_for_bit(dz):
    flat = stack(slices=1)[0]
    site = li.random_site(flat, 4, "white_matter")
    seed = li.irregular_mask(flat, site, 8.0, seed=1).float() * 0.5
    rates = [(10.0, 20.0, 0.05)]
    plane = grow_tumour(flat, site, [30.0, 90.0], initial=seed, rates=rates)
    deep = grow_tumour(
        column(flat, 5, dz), (2, *site), [30.0, 90.0], initial=seed.expand(5, -1, -1), rates=rates
    )
    for a, b in zip(plane, deep, strict=True):
        for layer in b:
            assert torch.equal(layer, a)


def test_diffusion_through_the_layers_spreads_at_2dt():
    flat = stack(slices=1)[0]
    white = replace(
        flat, labels=torch.full_like(flat.labels, flat.label_names.index("white_matter"))
    )
    vol = column(white, 41, 1.0)
    params = GrowthParams(rho=1e-12, d_grey=0.5, d_white=0.5)
    first, last = grow_tumour(vol, (20, 64, 64), [0.0, 30.0], params)
    assert float(last.sum()) == pytest.approx(float(first.sum()), rel=1e-4)
    z2 = (torch.arange(41) - 20.0)[:, None, None] ** 2
    spread = [float((u * z2).sum() / u.sum()) for u in (first, last)]
    assert spread[1] - spread[0] == pytest.approx(2 * 0.5 * 30, rel=2e-2)


def test_the_displacement_keeps_the_volume_of_tissue_outside():
    flat = stack(slices=1, matrix=32)[0]
    tissue = replace(flat, labels=torch.full_like(flat.labels, flat.label_names.index("csf")))
    vol = column(tissue, 64, 3.5)  # 3.5 mm cubes
    cells = torch.meshgrid(*(torch.arange(n) - n / 2 for n in vol.pd.shape), indexing="ij")
    z, y, x = (c * 3.5 for c in cells)
    ball = (z**2 + (y - 45) ** 2 + x**2) < 22**2
    added = 4 / 3 * math.pi * 30**3
    moved = ops.displace(ops.fill(vol, ball, {}, "marked"), (32.0, 32.0, 32.0), added)
    got = ops.tissue_mask(moved, "marked")
    assert float(got.sum()) == pytest.approx(float(ball.sum()), rel=0.05)
    radius = lambda m: float(((z**2 + y**2 + x**2).sqrt()[m]).mean())  # noqa: E731
    r0 = radius(ball)
    assert radius(got) - r0 == pytest.approx((r0**3 + 30**3) ** (1 / 3) - r0, abs=1.0)


def test_a_tumour_course_is_one_body_and_comes_back_as_it_went_in():
    layers = stack()
    days = [300.0, 600.0]
    out = pc.course(layers, days, kind="tumour", seed=3)
    assert len(out) == 2 and len(out[0]) == 9 and not isinstance(out[0], Slab)
    early, late = (one_body(day) for day in out)
    assert 1 < len(early) < len(late) + 1 and len(late) > 2
    assert out[1][4].record["course"]["added_volume_mm3"] > 0
    assert out[1][4].record["volume"]["index"] == 4 and layers[4].lesion.sum() == 0
    cut = pc.course(layers, days, kind="tumour", treatment=tr.Surgery(day=600), seed=3)[1]
    assert sum(float(m.lesion.sum()) for m in cut) < sum(float(m.lesion.sum()) for m in out[1])
    thick = slab([replace(m, slice_mm=36.0) for m in layers])
    again = pc.course(thick, days, kind="tumour", seed=3)[1]
    assert isinstance(again, Slab) and len(again.layers) == 9
    for a, b in zip(again.layers, out[1], strict=True):
        assert torch.equal(a.t2_ms, b.t2_ms) and a.slice_mm == 36.0


def test_a_slab_of_layers_with_their_own_thickness_is_refused_where_its_own_counts():
    layers = stack(slices=5, slice_mm=2.0, matrix=16)
    seq = parsed_sequence("spin_echo", matrix=(16, 16), fov_mm=(224.0, 224.0), slice_mm=10.0,
                          tr_ms=3000.0, te_ms=90.0, dwell_us=20.0)  # fmt: skip
    scanner = ScannerCondition(3.0, 1, coil_seed=None)
    noise = lambda maps: scan(seq, maps, scanner, noise_seed=1).noise_std  # noqa: E731
    with pytest.raises(ValueError, match=r"span 10 mm, and their slice_mm says 2 mm"):
        noise(slab(layers))
    with pytest.raises(ValueError, match="span 10 mm"):
        pc.course(slab(layers), [300.0], kind="tumour", seed=3)
    whole = [replace(m, slice_mm=10.0) for m in layers]
    assert noise(slab(whole)) == noise(whole[2]) == pytest.approx(noise(layers[2]) / 5)
    assert noise(slab(layers[2:3])) == noise(layers[2])  # one layer is its own slab


def test_a_stroke_is_one_region_and_ms_lesions_are_bodies():
    layers = stack(matrix=128, slice_mm=3.0)
    late = pc.course(layers, [1.0, 180.0], kind="stroke", seed=5)
    assert len(one_body(late[0])) > 2
    ms = pc.course(layers, [500.0], kind="multiple_sclerosis", seed=2)[0]
    assert len(occupied(ms)) > 1 and len(ms[0].record["course"]["lesions"]) >= 3
    mask = li.irregular_mask(layers, (4, 100, 100), 8.0, seed=1)
    assert mask.shape == (9, 256, 256) and int(mask.any((1, 2)).sum()) >= 5
    per_layer = mask.sum((1, 2))
    assert per_layer[4] == per_layer.max() and per_layer[0] < per_layer[4]


def test_insert_lesion_and_uptake_on_layers_and_slab():
    layers = stack()
    mask = li.irregular_mask(layers, li.random_site(layers, 2, "white_matter"), 12.0, seed=1)
    out = li.insert_lesion(layers, mask, kind="tumour_rim", edge_mm=0)
    for i, (m, before) in enumerate(zip(out, layers, strict=True)):
        assert torch.equal(m.lesion >= 0.5, mask[i] & (before.pd > 0))
        assert m.record["inserted"][0]["kind"] == "tumour_rim"
        assert m.label_names == out[0].label_names
    soft = li.insert_lesion(layers, mask, kind="tumour_rim", edge_mm=4.0)
    outside = [i for i in range(9) if not mask[i].any()]
    assert any(soft[i].lesion.max() > 0.01 for i in outside)  # the edge is soft through z too
    after = tm.uptake(out, 5.0)
    for a, m in zip(after, out, strict=True):
        assert torch.equal(a.t1_ms, tm.uptake(m, 5.0).t1_ms)
    thick = slab([replace(m, slice_mm=36.0) for m in layers])
    both = li.insert_lesion(thick, mask, kind="tumour_rim", edge_mm=0)
    assert isinstance(both, Slab) and torch.equal(both.lesion, torch.stack(
        [m.lesion for m in out]).mean(0))  # fmt: skip
    assert isinstance(tm.uptake(both, 5.0), Slab)
    with pytest.raises(ValueError, match="grid"):
        li.insert_lesion(layers, mask[0], kind="tumour_rim")
    with pytest.raises(TypeError, match="needs TissueMaps"):
        pc.course("brain", [1.0], kind="stroke", seed=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("deep", [False, True])
def test_the_growth_kernel_is_the_torch_loop_bit_for_bit(deep):
    from spectramr_io import growth_step

    g = torch.Generator().manual_seed(0)
    shape = (5, 33, 47) if deep else (33, 47)
    u = torch.rand(shape, generator=g).cuda()
    faces = [torch.rand(s, generator=g).cuda() * 0.2 for s in (
        (*shape[:-2], 32, 47), (*shape[:-2], 33, 46))]  # fmt: skip
    dz = torch.rand(4, 33, 47, generator=g).cuda() * 0.2 if deep else None
    for kill in (False, True):
        step = growth_step.Step(7, 0.3, 0.012, kill, 0.98, 0.004, 3 if deep else 0)
        got = growth_step.advance(u, (*faces, dz), step)
        assert torch.equal(got, growth_step.advance_torch(u, (*faces, dz), step))
