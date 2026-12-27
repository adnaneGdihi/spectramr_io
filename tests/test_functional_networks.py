"""Active regions along the cortex, networks, negative responses and draining veins, each against a
reference of its own."""

import dataclasses
import heapq
import math

import numpy as np
import pytest
import torch
from spectramr_io import patient_twin as pt
from spectramr_io.functional_networks import (
    NETWORKS,
    Veins,
    along_ribbon,
    draw_networks,
    draw_veins,
)
from spectramr_io.functional_paradigm import HRF, Events, Rest, blocks, region_courses
from spectramr_io.functional_regions import NEGATIVE_RATIO, FunctionalSpec, placed_regions
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.functional_tissue import t2_prime_map
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.tissue_ops import tissue_mask

CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))
DEVICES = ("cpu", CUDA)
ALWAYS = Events((-60.0,), (600.0,))
SHARP = HRF(spread=0.0)
N = 32
SCANNER = ScannerCondition(3.0, n_coils=2, coil_seed=1)


def head(slices=3, device="cpu", matrix=64, pathology="healthy", seed=3):
    return render_volume(
        pt.PatientSpec("brain", pathology, seed), matrix=matrix, fov_mm=224, slices=slices,
        slice_mm=5.0, field_t=3.0, device=device,
    )  # fmt: skip


def grey_of(maps):
    return torch.stack([tissue_mask(m, "cortical_grey") & (m.lesion <= 0) for m in maps])


def series(maps, volumes, spec, **kw):
    proto = FunctionalProtocol(volumes, matrix=(N, N), dwell_us=8.0, tr_s=2.0, te_ms=30.0)
    return functional_series(maps, SCANNER, proto, spec, **{"noise_seed": None, **kw})


def shortest(free, seeds, step, reach):
    """Dijkstra over the cells, one by one."""
    hz, hy, hx = step
    ways = [(0, b, c, math.hypot(b * hy, c * hx)) for b in (-1, 0, 1) for c in (-1, 0, 1) if b or c]
    ways += [(1, 0, 0, hz), (-1, 0, 0, hz)]
    best = np.full(free.shape, np.inf)
    heap = [(d, cell) for cell, d in seeds.items() if free[cell]]
    while heap:
        d, cell = heapq.heappop(heap)
        if d >= best[cell] or d > reach:
            continue
        best[cell] = d
        for *by, length in ways:
            to = tuple(p + q for p, q in zip(cell, by, strict=True))
            if all(0 <= p < n for p, n in zip(to, free.shape, strict=True)) and free[to]:
                heapq.heappush(heap, (d + length, to))
    return best


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("step", [(5.0, 1.75, 1.75), (3.0, 2.0, 1.5)])
def test_the_length_along_the_ribbon_is_that_of_a_shortest_path(device, step):
    free = torch.rand((3, 24, 30), generator=torch.Generator().manual_seed(0)) < 0.7
    seeds = [{(1, 12, 15): 0.0, (1, 12, 16): 1.0}, {(0, 2, 2): 0.5}]
    for i in seeds:
        free[next(iter(i))] = True
    start = torch.full((2, *free.shape), float("inf"))
    for q, cells in enumerate(seeds):
        for cell, d in cells.items():
            start[(q, *cell)] = d
    got = along_ribbon(free.to(device), start.to(device), step, 20.0).cpu().numpy()
    want = np.stack([shortest(free.numpy(), s, step, 20.0) for s in seeds])
    # A length at the reach may fall on either side of it.
    clear = np.abs(np.where(np.isinf(want), 0, want) - 20.0) > 1e-3
    assert np.isfinite(want).sum() > 500
    np.testing.assert_allclose(got[clear], want[clear], rtol=1e-5)


def test_a_region_follows_the_ribbon_and_does_not_jump_a_sulcus():
    # Two banks of grey matter 4 mm apart that meet at the bottom.
    free = torch.zeros((1, 40, 20), dtype=torch.bool)
    free[0, :30, 5:8] = free[0, :30, 10:13] = True
    free[0, 28:30, 5:13] = True
    start = torch.full((1, *free.shape), float("inf"))
    start[0, 0, 10, 6] = 0.0
    length = along_ribbon(free, start, (5.0, 1.0, 1.0), 12.0)[0, 0]
    assert float(length[20, 6]) == 10.0 and not torch.isfinite(length[10, 10:13]).any()
    whole = along_ribbon(free, start, (5.0, 1.0, 1.0), 60.0)[0, 0]
    assert 30 < float(whole[10, 11]) < 45  # down one bank and up the other


@pytest.mark.parametrize("device", DEVICES)
def test_networks_lie_in_cortex_apart_and_where_their_names_say(device):
    names = tuple(NETWORKS)
    maps = head(22, device)
    spec = FunctionalSpec(tuple(blocks(on_s=4, off_s=4, count=1) for _ in names), 1, networks=names)
    masks, places = placed_regions(maps, spec)
    assert masks.device.type == device and len(masks) == len(places) == spec.region_count == 8
    grey = grey_of(maps)
    assert not (masks & ~grey).any() and int(masks.sum(0).max()) == 1
    assert (masks.flatten(1).sum(1) > 20).all()
    assert int((masks.flatten(2).any(2).sum(1) > 1).sum()) >= 4  # goes on in the next slice
    at = {p["node"]: p["place_mm"] for p in places}
    assert at["left_parietal"][0] < 0 < at["right_parietal"][0]
    assert at["left_visual"][1] < at["posterior_cingulate"][1] < at["medial_prefrontal"][1]
    assert spec.conditions(8) == [0, 0, 0, 0, 1, 1, 2, 2]
    # The places come from the seed of the experiment, and move between patients.
    assert torch.equal(masks, placed_regions(maps, spec)[0])
    assert places != placed_regions(maps, dataclasses.replace(spec, seed=2))[1]
    if device != "cpu":
        assert torch.equal(masks.cpu(), placed_regions(head(22), spec)[0])


def test_a_network_that_the_slices_do_not_hold_is_refused_dropped_or_moved():
    maps = head(7)  # up to 17 mm; the motor nodes lie at some 40
    spec = FunctionalSpec(
        (blocks(on_s=4, off_s=4, count=1),) * 2, 1, networks=("motor", "visual"), hrf=SHARP
    )
    with pytest.raises(ValueError, match="do not hold left_motor at .* right_motor"):
        placed_regions(maps, spec)
    dropped = dataclasses.replace(spec, outside="drop")
    masks, places = placed_regions(maps, dropped)
    assert [p.get("dropped", False) for p in places] == [True, True, False, False]
    assert masks.flatten(1).any(1).tolist() == [False, False, True, True]
    moved, there = placed_regions(maps, dataclasses.replace(spec, outside="move"))
    assert moved.flatten(1).any(1).all() and there[0]["moved_mm"] > 15
    out = series(head(7, matrix=N), 2, dropped)
    assert len(out.region_fraction) == 4 and not out.region_fraction[:2].any()
    assert out.record["places"][0]["dropped"]
    with pytest.raises(ValueError, match="do not hold"):
        placed_regions(maps, dataclasses.replace(dropped, networks=("motor",)))


def test_a_region_is_one_piece_within_its_reach():
    maps = head(5)
    masks, places = draw_networks(maps, grey_of(maps), ("default_mode",), 12.0, 4, "move")
    step = (5.0, *(f / n for f, n in zip(maps[0].fov_mm, masks.shape[2:], strict=True)))
    for mask, place in zip(masks.numpy(), places, strict=True):
        first = np.argwhere(mask)[0]
        # Within the region alone every cell can be reached.
        assert np.isfinite(shortest(mask, {tuple(first): 0.0}, step, 1e9))[mask].all()
        assert mask.sum() * step[1] * step[2] < 3 * math.pi * place["radius_mm"] ** 2


def test_no_region_in_a_lesion_and_none_without_cortex():
    maps = head(3, pathology="tumour")
    masks, _ = placed_regions(maps, FunctionalSpec(ALWAYS, 2, networks=("motor",), outside="move"))
    assert any(bool((m.lesion > 0).any()) for m in maps)
    assert not (masks.any(0) & torch.stack([m.lesion > 0 for m in maps])).any()
    with pytest.raises(ValueError, match="no cortical grey"):
        draw_networks(maps, torch.zeros_like(masks[0]), ("motor",), 10.0, 1, "move")


def test_networks_at_rest_correlate_as_the_true_matrix():
    rest = Rest(networks=3, correlation=0.6, between=-0.4)
    of = [0, 0, 1, 1, 2, 2]
    want = np.array([[1.0 if p == q else 0.6 * (1.0 if of[p] == of[q] else -0.4) for q in range(6)] for p in range(6)])  # fmt: skip
    np.testing.assert_allclose(rest.correlations(of), want)
    # Over patients: one run of tones has a spread of its own.
    times = np.arange(0, 2000.0, 2.0)
    got = np.mean(
        [np.corrcoef(region_courses(rest, HRF(), of, times, s), rowvar=False) for s in range(60)], 0
    )
    np.testing.assert_allclose(got, want, atol=0.05)
    out = series(head(3, matrix=N), 4, FunctionalSpec(Rest(networks=2, between=-0.5), 1, networks=("default_mode", "motor"), outside="move"))  # fmt: skip
    assert out.correlation.shape == (6, 6)
    assert float(out.correlation[0, 5]) == pytest.approx(-0.35)
    assert float(out.correlation[0, 3]) == pytest.approx(0.7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["tissues", "shared"])
def test_veins_and_negative_responses_agree_with_a_full_play_of_the_cells(device, method):
    maps = head(1, device, matrix=N)
    relative = (1.0, NEGATIVE_RATIO)
    spec = FunctionalSpec(
        ALWAYS, 1, networks=("motor",), outside="move", hrf=SHARP, radius_mm=20.0, relative_amplitudes=relative,
        veins=Veins(ratio=5.0),
    )  # fmt: skip
    out = series(maps, 1, spec, method=method)
    masks = placed_regions(maps, spec)[0]
    assert out.vein_fraction.any()
    # The same veins, and a play in which every cell has its own R2'.
    veins = draw_veins(maps, masks, spec.veins, spec.seed)
    fall = sum(
        0.8 * r * (m.float() + 4.0 * v.float())
        for r, m, v in zip(relative, masks[:, 0], veins[:, 0], strict=True)
    )
    rate = 1000.0 / t2_prime_map(maps[0], table="published") - fall
    seq = FunctionalProtocol(1, matrix=(N, N), dwell_us=8.0, tr_s=2.0, te_ms=30.0).sequence(5.0)
    full = play(
        seq, maps[0], SCANNER, matrix=(N, N), noise_seed=None,
        t2_prime_ms=(1000.0 / rate).float(), method="cells",
    ).signal  # fmt: skip
    k = np.concatenate([e.k for e in seq.timeline()])
    row, column = (np.rint(k[:, i] * 0.224).astype(np.int64) + N // 2 for i in (1, 0))
    still = series(maps, 1, dataclasses.replace(spec, amplitude_per_s=0.0), method=method)
    change = (out.kspace - still.kspace).abs().amax()
    assert change > 20 * (out.kspace[0, 0][:, row, column] - full).abs().amax()


@pytest.mark.parametrize("device", DEVICES)
def test_the_percent_change_is_the_sum_over_the_cells_of_a_voxel(device):
    maps = head(2, device, matrix=N)
    spec = FunctionalSpec(
        blocks(on_s=8, off_s=8, count=2), 1, networks=("motor", "visual"), outside="move", radius_mm=15.0,
        relative_amplitudes=(1.0, 0.5, -0.5, 1.0), veins=Veins(ratio=4.0, share=0.3), hrf=SHARP,
    )  # fmt: skip
    out = series(maps, 3, spec)
    masks = placed_regions(maps, spec)[0]
    veins = draw_veins(maps, masks, spec.veins, 1).cpu().numpy()
    over, want = maps[0].oversample, np.zeros((2, N, N))
    fraction = np.zeros((2, N, N))
    for s, m in enumerate(maps):
        prime = t2_prime_map(m, table="published").cpu().double().numpy()
        pd, t1, t2 = (v.cpu().double().numpy() for v in (m.pd, m.t1_ms, m.t2_ms))
        angle = math.radians(77.0)
        for y, x in zip(*np.nonzero(out.region_fraction[:, s].sum(0).cpu().numpy()), strict=True):
            on = off = 0.0
            for a in range(y * over, (y + 1) * over):
                for b in range(x * over, (x + 1) * over):
                    if not pd[a, b]:
                        continue
                    e = math.exp(-2000.0 / t1[a, b])
                    size = pd[a, b] * (1 - e) / (1 - math.cos(angle) * e)
                    size *= math.exp(-30.0 / t2[a, b] - 30.0 / prime[a, b])
                    rate = 0.0
                    for q, r in enumerate((1.0, 0.5, -0.5, 1.0)):
                        if masks[q, s, a, b]:
                            rate = 0.8 * r * (4.0 if veins[q, s, a, b] else 1.0)
                            fraction[s, y, x] += veins[q, s, a, b] / over**2
                    off += size
                    on += size * math.exp(0.030 * rate)
            want[s, y, x] = 100 * (on / off - 1)
    assert want.min() < -0.5 and want.max() > 2
    np.testing.assert_allclose(out.percent_change.cpu().numpy(), want, atol=2e-4)
    np.testing.assert_allclose(out.vein_fraction.cpu().numpy(), fraction, atol=1e-6)
    np.testing.assert_allclose(
        veins.sum((1, 2, 3)), 0.3 * masks.sum((1, 2, 3)).cpu().numpy(), atol=0.5 + 1e-6
    )


def test_a_vein_rises_later_and_beside_csf():
    maps = head(1, matrix=N)
    spec = FunctionalSpec(
        blocks(on_s=20, off_s=20, count=1), 1, networks=("motor",), outside="move", hrf=SHARP, veins=Veins(ratio=3.0, delay_s=2.0),
    )  # fmt: skip
    out = series(maps, 25, spec)
    np.testing.assert_allclose(out.vein_courses[1:, 0], 3 * out.courses[:-1, 0], atol=1e-5)
    masks = placed_regions(maps, spec)[0]
    veins = draw_veins(maps, masks, spec.veins, 1)[:, 0]
    wet = tissue_mask(maps[0], "csf").numpy()
    near = np.zeros_like(wet)
    for a, b in np.argwhere(wet):
        near[max(a - 1, 0) : a + 2, max(b - 1, 0) : b + 2] = True
    for mask, vein in zip(masks[:, 0].numpy(), veins.numpy(), strict=True):
        pial = mask & near
        assert not (vein & ~mask).any()
        assert not (vein & ~pial).any() or not (pial & ~vein).any()
    assert Veins().at(3.0)["status"] == "interpolated" and 4.6 < Veins().at(3.0)["ratio"] < 9.7
    assert out.record["veins"]["status"] == "given" and len(out.record["places"]) == 2


def test_wrong_networks_are_refused_by_name():
    task = blocks(on_s=4, off_s=4, count=1)
    wrong = [
        ({"networks": ("salience",)}, "salience"),
        ({"networks": ("motor", "motor")}, "distinct"),
        ({"networks": ("motor",), "regions": 2}, "conflicts"),
        ({"networks": ("motor",), "relative_amplitudes": (1.0,)}, "needs 2"),
        ({"veins": 0.1}, "veins"),
        ({"networks": ("motor",), "outside": "ignore"}, "outside"),
        ({"outside": "drop"}, "belongs to networks"),
        ({"paradigm": Rest(networks=3), "networks": ("motor",)}, "Rest has 3"),
        ({"paradigm": Rest(networks=1, regions_per_network=2), "networks": ("motor",)}, "regions_per_network"),
        ({"paradigm": Rest(), "relative_amplitudes": (1.0, -1.0, 1.0, 1.0)}, "between"),
    ]  # fmt: skip
    for kw, message in wrong:
        with pytest.raises(ValueError, match=message):
            FunctionalSpec(**{"paradigm": task, "seed": 1, **kw})
    for kw in ({"networks": 3, "between": -0.6}, {"networks": 1, "between": 0.2}):
        with pytest.raises(ValueError, match="between"):
            Rest(**kw)
    for kw in ({"ratio": 0.5}, {"share": 0.0}, {"delay_s": -1.0}):
        with pytest.raises(ValueError, match="Veins"):
            Veins(**kw)
