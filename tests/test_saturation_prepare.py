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
    """The magnetisation by the equations of M+, M- and Mz of every pool, for cell ``i``."""
    t1, t2, _, ppm, b0, b1 = (float(m[i]) for m in maps[:6])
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
    line = b0 + ppm * larmor
    at = [line, *(line + s[0] * larmor for s in spec["solutes"])]
    pools, n = count + 2, 3 * (count + 1) + 1
    z = lambda p: 2 * (count + 1) + p  # noqa: E731

    def generator(offset, amplitude):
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
    cos = math.cos(math.radians(spec["flip_deg"] * b1))
    turn = spoil.clone()
    for p in range(count + 1):
        turn[z(p), z(p)] = cos
    pulse_s = spec["step_s"] * len(spec["pulse"])
    train_s = spec["pulses"] * pulse_s + (spec["pulses"] - 1) * spec["gap_s"]
    rest = spec["tr_s"] - train_s - spec["delay_s"]
    exp = lambda a, t: torch.linalg.matrix_exp(a * t)  # noqa: E731
    state = torch.tensor([0.0] * (2 * (count + 1)) + [*ratio, 1.0], dtype=torch.complex128)
    out = []
    for e, (offset_ppm, amplitude) in enumerate(spec["images"]):
        offset = offset_ppm * larmor
        free = generator(offset, 0.0)
        train = spoil
        for p in range(spec["pulses"]):
            if p:
                train = exp(free, spec["gap_s"]) @ train
            for v in spec["pulse"]:
                train = exp(generator(offset, amplitude * v), spec["step_s"]) @ train
        ready = exp(free, spec["delay_s"]) @ spoil @ train
        cycle = ready @ exp(free, rest) @ turn
        if spec["steady"]:
            for _ in range(400):
                state = cycle @ state
        else:
            state = (cycle if e else ready) @ state
        e1 = math.exp(-spec["tr_s"] * seen)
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
    # Few enough pulses that every device lets them act on states and forms no matrix.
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


@pytest.mark.parametrize("change, says", [
    ({"lineshape": "box"}, "unknown lineshape"), ({"tr_s": 0.1}, "do not fit in a TR"),
    ({"solutes": [[1.0, 1.0, 0.1]] * 9}, "at most 8"), ({"images": []}, "an image"),
    ({"images": [[1.0, -2.0]]}, "not negative"), ({"flip_deg": 200.0}, "flip"),
])  # fmt: skip
def test_an_unphysical_specification_is_refused(change, says):
    with pytest.raises(ValueError, match=says):
        spec_of(**change)
