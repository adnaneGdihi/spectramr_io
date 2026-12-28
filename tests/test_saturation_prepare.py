"""``saturation:prepare`` against a Bloch-McConnell reference written here in another basis (complex
transverse components, torch's matrix exponential), the device against the host, and refusals."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import _native, dispatch, gpu
from spectramr_io.saturation_entries import PREPARE

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
GAMMA = 42.577
#: ppm, T1 s, T2 s; ratio, rate 1/s.
NOE = (-1.75, -2.25, -2.75, -3.25, -3.75)
SOLUTES = [(3.5, 1.3, 0.1), (2.0, 1.3, 0.17), (3.0, 1.3, 0.2), *((p, 1.3, 0.005) for p in NOE)]
SIZES = [(6.5e-4, 30.0), (1.8e-4, 1100.0), (1.8e-4, 5500.0), *[(9e-4, 16.0)] * 5]
IMAGES = [(3.5, 2.0), (-3.5, 2.0), (0.2, 1.0), (12.0, 5.0), (100.0, 2.0), (3.5, 0.0)]


def spec_of(**change):
    given = {
        "field_t": 3.0, "solutes": [list(s) for s in SOLUTES], "bound_t1_s": 1.0,
        "lineshape": "super_lorentzian", "pulse": [0.4, 1.3, 1.3, 0.4], "step_s": 0.005,
        "pulses": 7, "gap_s": 0.01, "delay_s": 0.004, "tr_s": 0.8, "flip_deg": 40.0,
        "steady": True, "images": [list(i) for i in IMAGES],
    }  # fmt: skip
    return _native.SaturationSpec(**(given | change))


def cells(n, device="cpu", solutes=8):
    """``n`` cells of random tissue and field, some empty."""
    g = torch.Generator().manual_seed(3)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g)  # noqa: E731
    pd = r(0.5, 1.0)
    pd[::11] = 0.0
    maps = [r(400, 3000), r(20, 200), pd, r(-0.2, 0.2), r(-80, 80), r(0.7, 1.3)]
    rows = [r(0.0, 0.16), r(15, 45), r(8, 13), r(-3.0, 1.0)]
    for ratio, rate in SIZES[:solutes]:
        rows += [ratio * r(0.5, 1.5), rate * r(0.5, 1.5)]
    return [t.to(torch.float32).to(device) for t in (*maps, torch.stack(rows))]


def reference(maps, i, spec):
    """The magnetisation by the equations of M+, M- and Mz of every pool, for cell ``i``. ``spoiled``, which
    the kernel has not, spoils after every pulse."""
    t1, t2, _, ppm = (float(m[i]) for m in maps[:4])
    # Of each image, the fields where the cell lies.
    place = spec.get("fields") or [0] * len(spec["images"])
    b0s, b1s = (torch.atleast_2d(m)[place, i].tolist() for m in maps[4:6])
    row = maps[6][:, i].double().tolist()
    count = len(spec["solutes"])
    ratio = [1.0, *row[4::2], row[0]]
    rate = [0.0, *row[5::2], row[1]]
    r1 = [0.0, *(1 / s[1] for s in spec["solutes"]), 1.0 / spec["bound_t1_s"]]
    seen = 1e3 / t1
    r1[0] = seen - sum(
        a * k * (r - seen) / (r - seen + k)
        for a, k, r in zip(ratio[1:], rate[1:], r1[1:], strict=True)
    )
    r2 = [1e3 / t2, *(1 / s[2] for s in spec["solutes"])]
    larmor = GAMMA * spec["field_t"]
    pools, n = count + 2, 3 * (count + 1) + 1
    z = lambda p: 2 * (count + 1) + p  # noqa: E731

    def generator(offset, amplitude, b0, b1):
        line = b0 + ppm * larmor
        at = [line, *(line + s[0] * larmor for s in spec["solutes"])]
        w1 = 2 * math.pi * GAMMA * amplitude * b1
        a = torch.zeros((n + 1, n + 1), dtype=torch.complex128)
        for p in range(count + 1):
            d = 2 * math.pi * (at[p] - offset)
            for sign, q in ((1, 2 * p), (-1, 2 * p + 1)):
                a[q, q] = complex(-r2[p], sign * d)
                a[q, z(p)] += -1j * sign * w1
                a[z(p), q] += -0.5j * sign * w1
        for p in range(pools):
            a[z(p), z(p)] -= r1[p]
            a[z(p), n] += r1[p] * ratio[p]
        for p in range(1, pools):
            forth = rate[p] * ratio[p]
            pairs = [(z(0), z(p))] + ([(0, 2 * p), (1, 2 * p + 1)] if p <= count else [])
            for w, q in pairs:
                a[w, w] -= forth
                a[q, w] += forth
                a[q, q] -= rate[p]
                a[w, q] += rate[p]
        g = _native.saturation_lineshape(spec["lineshape"], offset - line - row[3] * larmor, row[2])
        a[z(count + 1), z(count + 1)] -= math.pi * w1**2 * g
        return a

    spoil = torch.eye(n + 1, dtype=torch.complex128)
    for q in range(2 * (count + 1)):
        spoil[q, q] = 0

    def excitation(b1):
        turn = spoil.clone()
        for p in range(count + 1):
            turn[z(p), z(p)] = math.cos(math.radians(spec["flip_deg"] * b1))
        return turn

    pulse_s = spec["step_s"] * len(spec["pulse"])
    train_s = spec["pulses"] * pulse_s + (spec["pulses"] - 1) * spec["gap_s"]
    rest = spec["tr_s"] - train_s - spec["delay_s"]
    exp = lambda a, t: torch.linalg.matrix_exp(a * t)  # noqa: E731
    state = torch.tensor([0.0] * (2 * (count + 1)) + [*ratio, 1.0], dtype=torch.complex128)
    out = []
    for e, (offset_ppm, amplitude) in enumerate(spec["images"]):
        offset = offset_ppm * larmor
        here = (b0s[e], b1s[e])
        free = generator(offset, 0.0, *here)
        gap = exp(free, spec["gap_s"]) @ (
            spoil if spec.get("spoiled") else torch.eye(n + 1, dtype=spoil.dtype)
        )
        steps = [
            exp(generator(offset, amplitude * v, *here), spec["step_s"]) for v in spec["pulse"]
        ]
        train = spoil
        for p in range(spec["pulses"]):
            for step in ([gap] if p else []) + steps:
                train = step @ train
        ready = exp(free, spec["delay_s"]) @ spoil @ train
        # The excitation is that of the image before, where the cell lay in that one.
        cycle = ready @ exp(free, rest) @ excitation(b1s[e if spec["steady"] else max(e - 1, 0)])
        if spec["steady"]:
            for _ in range(400):
                state = cycle @ state
        else:
            state = (cycle if e else ready) @ state
        e1 = math.exp(-spec["tr_s"] * seen)
        cos = math.cos(math.radians(spec["flip_deg"] * b1s[e]))
        over = (1 - e1) / (1 - cos * e1) if spec["steady"] else 1.0
        out.append(float(state[z(0)].real) / over)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steady", [True, False])
@pytest.mark.parametrize("lineshape", ["super_lorentzian", "gaussian", "lorentzian"])
def test_the_kernel_agrees_with_the_reference(device, steady, lineshape):
    given = {
        "field_t": 3.0, "solutes": [list(s) for s in SOLUTES], "bound_t1_s": 1.0,
        "lineshape": lineshape, "pulse": [0.4, 1.3, 1.3, 0.4] if steady else [0.4, 1.3, 1.5], "step_s": 0.005, "pulses": 7,
        "gap_s": 0.01, "delay_s": 0.004, "tr_s": 0.8, "flip_deg": 40.0, "steady": steady,
        "images": [list(i) for i in IMAGES],
    }  # fmt: skip
    maps = cells(6, device)
    got = dispatch.op(PREPARE, *maps, spec=_native.SaturationSpec(**given)).cpu()
    host = [m.cpu() for m in maps]
    for i in range(1, 6):
        want = torch.tensor(reference(host, i, given), dtype=torch.float32)
        assert float((got[:, i] - want).abs().max()) < 1e-6, (i, got[:, i], want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("field_t", [1.5, 3.0, 7.0])
@pytest.mark.parametrize("steady", [True, False])
def test_shaped_trains_agree_with_the_reference_over_field_offset_and_power(
    device, field_t, steady
):
    # Few enough pulses that the host lets them act on states; the device forms their matrix.
    given = {
        "field_t": field_t, "solutes": [list(s) for s in SOLUTES], "bound_t1_s": 1.0,
        "lineshape": "super_lorentzian", "pulse": [0.3, 1.0, 1.7, 1.0, 0.3], "step_s": 0.004,
        "pulses": 2, "gap_s": 0.03, "delay_s": 0.002, "tr_s": 0.5, "flip_deg": 25.0,
        "steady": steady,
        "images": [[o, a] for a in (0.3, 2.0, 12.0) for o in (0.0, 0.4, -2.75, 3.5, -20.0)],
    }  # fmt: skip
    maps = cells(3, device)
    got = dispatch.op(PREPARE, *maps, spec=_native.SaturationSpec(**given)).cpu()
    host = [m.cpu() for m in maps]
    for i in (1, 2):
        want = torch.tensor(reference(host, i, given), dtype=torch.float32)
        assert float((got[:, i] - want).abs().max()) < 1e-6, (i, got[:, i], want)


def series(steady, solutes, pulse):
    """Ten offsets, each image in other fields, but for two that share theirs with an earlier one.
    Two shaped pulses act on states on the host and are a matrix on the device."""
    change = {"pulse": pulse, "step_s": 0.06 / len(pulse), "pulses": 2, "gap_s": 0.03, "tr_s": 0.7,
              "flip_deg": 70.0, "steady": steady, "solutes": [list(s) for s in SOLUTES[:solutes]],
              "images": [[100.0, 0.0], *([-4.0 + e, 1.5] for e in range(9))],
              "fields": [0, 1, 2, 3, 1, 4, 5, 0, 6, 7]}  # fmt: skip
    return {"field_t": 3.0, "bound_t1_s": 1.0, "lineshape": "super_lorentzian", "delay_s": 0.004,
            **change}  # fmt: skip


def in_fields(maps, rows):
    """``maps`` with ``rows`` of random B0 and B1+."""
    g = torch.Generator().manual_seed(8)
    r = torch.rand((2, rows, maps[2].numel()), generator=g).to(maps[2].device)
    return [*maps[:4], 160 * r[0] - 80, 0.7 + 0.6 * r[1], maps[6]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steady", [True, False])
@pytest.mark.parametrize("solutes", [1, 8])
@pytest.mark.parametrize("pulse", [[1.0], [0.3, 1.0, 1.7, 1.0, 0.3]])
def test_a_series_in_changing_fields_agrees_with_the_reference(device, steady, solutes, pulse):
    given = series(steady, solutes, pulse)
    maps = in_fields(cells(4, device, solutes), 8)
    got = dispatch.op(PREPARE, *maps, spec=_native.SaturationSpec(**given)).cpu()
    host = [m.cpu() for m in maps]
    for i in range(1, 4):
        want = torch.tensor(reference(host, i, given), dtype=torch.float32)
        assert float((got[:, i] - want).abs().max()) < 1e-6, (i, got[:, i], want)
    if steady:
        return
    # What each image leaves is that of its own fields: those of the next give something else.
    late = [reference(host, 1, given | {"images": given["images"][: e + 1],
                                        "fields": [given["fields"][e]] * (e + 1)})[-1]
            for e in range(3)]  # fmt: skip
    assert max(abs(float(got[e, 1]) - late[e]) for e in range(3)) > 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steady", [True, False])
@pytest.mark.parametrize("pulse", [[1.0], [0.3, 1.0, 1.7, 1.0, 0.3]])
def test_equal_rows_of_the_fields_are_one_field(device, steady, pulse):
    given = series(steady, 3, pulse)
    maps = cells(300, device, 3)
    alike = [*maps[:4], *(m.expand(8, -1) for m in maps[4:6]), maps[6]]
    got = dispatch.op(PREPARE, *alike, spec=_native.SaturationSpec(**given))
    one = _native.SaturationSpec(**(given | {"fields": None}))
    assert torch.equal(got, dispatch.op(PREPARE, *maps, spec=one))


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs a GPU")
@pytest.mark.parametrize("solutes", [0, 1, 8])
@pytest.mark.parametrize("steady", [True, False])
def test_the_device_agrees_with_the_host(solutes, steady):
    spec = spec_of(solutes=[list(s) for s in SOLUTES[:solutes]], steady=steady)
    # More cells than one launch holds with eight lines.
    n = 12_000
    maps = cells(n, solutes=solutes)
    host = dispatch.op(PREPARE, *maps, spec=spec)
    there = dispatch.op(PREPARE, *(m.cuda() for m in maps), spec=spec).cpu()
    assert float((host - there).abs().max()) < 1e-6
    assert float((there / host - 1).abs().max()) < 2e-5


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs a GPU")
@pytest.mark.parametrize("solutes", [0, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("steady", [True, False])
@pytest.mark.parametrize(
    "pulse", [[1.0], [0.2, 0.7, 1.0, 0.7, 0.2], [0.3, 1.0, 1.0, 0.3], [0.2, 0.9, 0.5]]
)
def test_trains_on_the_device_agree_with_the_host(solutes, steady, pulse):
    """Every number of solutes at which the kernel changes, powers whose products end in either place, and
    pulses of one step, mirrored with an odd and an even number of steps, and not mirrored."""
    maps = cells(67, solutes=solutes)
    for pulses, gap in [(1, 0.0), (2, 0.0), (2, 0.01), (3, 0.0), (6, 0.01), (7, 0.0), (20, 0.01)]:
        spec = spec_of(
            solutes=[list(s) for s in SOLUTES[:solutes]], pulse=pulse, step_s=0.03 / len(pulse),
            pulses=pulses, gap_s=gap, tr_s=2.0, steady=steady,
        )  # fmt: skip
        here = dispatch.op(PREPARE, *maps, spec=spec)
        there = dispatch.op(PREPARE, *(m.cuda() for m in maps), spec=spec).cpu()
        assert float((here - there).abs().max()) < 2e-7, (pulses, gap)


@pytest.mark.parametrize("device", DEVICES)
def test_without_pools_and_power_the_weight_is_exactly_one(device):
    maps = cells(500, device, solutes=0)
    maps[6][0] = 0.0
    steady = spec_of(solutes=[], images=[[10.0, 0.0], [3.0, 0.0]])
    assert bool((dispatch.op(PREPARE, *maps, spec=steady) == 1).all())
    single = spec_of(solutes=[], steady=False, images=[[10.0, 0.0], [3.0, 0.0]])
    first, second = dispatch.op(PREPARE, *maps, spec=single)
    assert bool((first == 1).all())
    # The second image starts with what the first excitation left.
    t1, _, pd, *_, b1, _ = maps
    turned = torch.cos(torch.deg2rad(40.0 * b1.double()))
    left = 1 - (1 - turned) * torch.exp(-800.0 / t1.double())
    assert float((second - left)[pd > 0].abs().max()) < 1e-7


@pytest.mark.parametrize("device", DEVICES)
def test_cells_that_cannot_be_simulated_are_refused(device):
    for row, value, says in [(0, 0.0, "t1_ms"), (2, float("nan"), "non-finite"),
                             (0, 5.0, "observed T1")]:  # fmt: skip
        maps = cells(40, device)
        maps[row][5] = value
        if says == "observed T1":
            maps[6][1] = 30.0
        with pytest.raises(ValueError, match=says):
            dispatch.op(PREPARE, *maps, spec=spec_of())
    # In a row that only the last image lies in.
    maps = in_fields(cells(40, device), 2)
    maps[5][1, 5] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        dispatch.op(PREPARE, *maps, spec=spec_of(fields=[0, 0, 0, 0, 0, 1]))
    with pytest.raises(ValueError, match="cells|b0_hz"):
        dispatch.op(PREPARE, *maps, spec=spec_of())


@pytest.mark.parametrize("change, says", [
    ({"lineshape": "box"}, "unknown lineshape"), ({"tr_s": 0.1}, "do not fit in a TR"),
    ({"solutes": [[1.0, 1.0, 0.1]] * 9}, "at most 8"), ({"images": []}, "an image"),
    ({"images": [[1.0, -2.0]]}, "not negative"), ({"flip_deg": 200.0}, "flip"),
    ({"fields": [0, 1]}, "each of the 6 images"), ({"fields": [0, 0, 0, 0, 0, 6]}, "row below 6"),
])  # fmt: skip
def test_an_unphysical_specification_is_refused(change, says):
    with pytest.raises(ValueError, match=says):
        spec_of(**change)
