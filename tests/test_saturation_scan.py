"""Magnetisation transfer and CEST scans of the twin: which side the spectrum dips on, B0, the lesion
ratio, the single-pool scan as a limit, undersampling, and what is refused."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import _native, gpu
from spectramr_io import patient_twin as pt
from spectramr_io.saturation_scan import (
    Readout,
    SaturationTrain,
    acquire_cest,
    acquire_mt,
    prepared,
)
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_encoding import played_kspace
from spectramr_io.tissue_pools import SOLUTES, pool_table, tissue_pools

N = 32
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 2, coil_seed=1, snr0=50.0)
MT = SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian")
GRE = Readout(
    "gradient_echo", (N, N), tr_ms=40.0, te_ms=8.0, flip_deg=8.0, sequence={"dummies": 60}
)
CEST = SaturationTrain(b1_ut=1.5, pulse_ms=100.0, pulses=20)
EPI = Readout("echo_planar", (N, N), tr_ms=5000.0, te_ms=40.0, flip_deg=90.0)


def patient(disease="healthy", device="cpu", field_t=3.0, matrix=N):
    spec = pt.PatientSpec("brain", disease, 5, tissue_cv=0.0)
    return pt.render_patient(spec, matrix=matrix, fov_mm=220.0, field_t=field_t, device=device)


def mean_of(maps, weight, label):
    here = (maps.labels == maps.label_names.index(label)) & (maps.pd > 0)
    assert bool(here.any()), label
    return weight[:, here].double().mean(1)


def spectrum(maps, pools, offsets, b0_hz=0.0, label="white_matter", train=CEST):
    scanner = replace(SCANNER, field_t=maps.field_t, b0_hz=b0_hz)
    w = prepared(maps, pools, scanner, train, [(o, train.b1_ut) for o in offsets], tr_ms=5000.0,
                 flip_deg=90.0, steady=True)  # fmt: skip
    return mean_of(maps, w, label)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solute", sorted(SOLUTES))
def test_each_solute_dips_on_its_own_side(device, solute):
    maps = patient(device=device)
    ppm = SOLUTES[solute].ppm
    none = {n: {"bound_ratio": 0.0} for n in maps.label_names}
    if solute in ("hydroxyl", "phosphocreatine"):  # little and none of it in the brain
        none = {n: row | {f"{solute}_ratio": 0.002} for n, row in none.items()}
    z = spectrum(maps, tissue_pools(maps, solutes=[solute], values=none), [ppm, -ppm])
    assert float(z[1] - z[0]) > 0.001


def test_the_spectrum_moves_with_b0():
    maps = patient()
    pools = tissue_pools(maps)
    offsets = [round(-1.0 + 0.1 * i, 1) for i in range(21)]
    shift = 0.4 * 42.577 * 3.0
    at = lambda b0: offsets[int(spectrum(maps, pools, offsets, b0).argmin())]  # noqa: E731
    assert at(0.0) == pytest.approx(0.0, abs=0.051)
    assert at(shift) == pytest.approx(0.4, abs=0.051)
    a = spectrum(maps, pools, [3.5, -3.5])
    b = spectrum(maps, pools, [3.9, -3.1], shift)
    assert float((a - b).abs().max()) < 1e-6


def ratio_of(images):
    return 100.0 * (images[0] - images[1]) / images[0]


@pytest.mark.parametrize("device", DEVICES)
def test_the_transfer_ratio_falls_in_the_lesion(device):
    maps = patient("multiple_sclerosis", device, matrix=112)
    pools = tissue_pools(maps)
    w = prepared(maps, pools, SCANNER, MT, [(15.66, 0.0), (15.66, 5.0)], tr_ms=40.0, flip_deg=15.0,
                 steady=True)  # fmt: skip
    white, lesion, csf = (
        float(ratio_of(mean_of(maps, w, n))) for n in ("white_matter", "ms_lesion", "ventricle")
    )
    assert white > lesion + 2.0 and lesion > csf + 20.0
    assert abs(csf) < 5.0


@pytest.mark.parametrize("device", DEVICES)
def test_the_images_show_the_weight(device):
    maps = patient(device=device)
    pools = tissue_pools(maps)
    scan = acquire_mt(
        maps, pools, SCANNER, train=MT, offset_hz=2000.0, readout=GRE, noise_seed=None
    )
    assert scan.kspace.shape == (2, 2, N, N) and scan.kspace.device.type == device
    grid = maps.oversample
    code = maps.label_names.index("white_matter")
    pure = torch.nn.functional.avg_pool2d((maps.labels == code)[None].float(), grid)[0] == 1
    x = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(scan.kspace, (-2, -1))), (-2, -1))
    size = x.abs().square().sum(1).sqrt()
    seen = float(ratio_of(size[:, pure].double().mean(1)))
    assert seen == pytest.approx(float(ratio_of(scan.weight[:, pure].double().mean(1))), abs=2.0)


@pytest.mark.parametrize("readout", [GRE, EPI])
def test_empty_pools_without_power_are_the_single_pool_scan(readout):
    maps = patient()
    empty = {n: {f"{s}_ratio": 0.0 for s in ("bound", *SOLUTES)} for n in maps.label_names}
    empty = {n: {**r, "bound_rate": 0.0, "bound_t2_us": 10.0} for n, r in empty.items()}
    pools = tissue_pools(maps, solutes=[], values=empty)
    train = MT if readout is GRE else CEST
    scan = acquire_mt(
        maps, pools, SCANNER, train=train, offset_hz=5e4, readout=readout, noise_seed=9
    )
    code = readout.encoding(maps.fov_mm, float(maps.slice_mm))
    seed = _native.derive_seed(9, "saturation_scan", [0])
    out = play(code.sequence, maps, SCANNER, matrix=(N, N), noise_seed=seed)
    want, sampled = played_kspace(out.signal, code, (N, N), maps.fov_mm)
    assert torch.equal(scan.kspace[0], want) and torch.equal(scan.sampled, sampled)
    assert bool((scan.weight[0][scan.weight[0] != 0] - 1).abs().max() < 1e-6)


def test_undersampling_keeps_the_lines_it_reads():
    maps = patient()
    pools = tissue_pools(maps)
    kw = {"train": MT, "offset_hz": 2000.0, "noise_seed": None}
    full = acquire_mt(maps, pools, SCANNER, readout=GRE, **kw)
    lines = list(range(0, N, 2))
    part = acquire_mt(maps, pools, SCANNER, readout=replace(GRE, lines=lines), **kw)
    assert part.sampled.any(1).nonzero().flatten().tolist() == lines
    assert torch.equal(part.kspace[:, :, lines], full.kspace[:, :, lines])
    assert not bool(part.kspace[:, :, 1::2].any())


@pytest.mark.parametrize("device", DEVICES)
def test_a_cest_series_and_its_noise(device):
    maps = patient(device=device)
    pools = tissue_pools(maps)
    offsets = [-300.0, 3.5, -3.5]
    run = lambda seed: acquire_cest(maps, pools, SCANNER, train=CEST, offsets_ppm=offsets,  # noqa: E731
                                    readout=EPI, noise_seed=seed)  # fmt: skip
    scan, quiet = run(4), run(None)
    assert scan.offsets_ppm.tolist() == offsets and scan.b1_ut == (1.5,) * 3
    assert scan.simulated and scan.record["simulated"] == "SIMULATED"
    assert torch.equal(scan.kspace, run(4).kspace)
    noise = scan.kspace - quiet.kspace
    assert float((noise[0] - noise[1]).abs().mean()) > 0.0
    w = quiet.weight[:, quiet.weight[0] > 0].mean(1)
    assert float(w[0]) > float(w[2])


def asymmetry(maps, pools, name, ppm, train=CEST):
    """``100 (Z(-ppm) - Z(ppm))`` of label ``name``."""
    z = spectrum(maps, pools, [-300.0, ppm, -ppm], train=train, label=name)
    return float(100 * (z[2] - z[1]) / z[0])


def test_the_published_solutes_of_the_tumour_raise_its_asymmetry():
    maps = patient("tumour")
    pools = tissue_pools(maps)
    rim = asymmetry(maps, pools, "tumour_rim", 3.5)
    # The values of the table give 0.8 points.
    assert rim > asymmetry(maps, pools, "white_matter", 3.5) + 0.5
    for quantity in ("amide_ratio", "noe_ratio"):
        same = {"tumour_rim": {quantity: pool_value("white_matter", quantity)}}
        assert asymmetry(maps, tissue_pools(maps, values=same), "tumour_rim", 3.5) < rim


def test_oedema_lies_between_white_matter_and_tumour_at_7_t():
    maps = patient("tumour", field_t=7.0)
    pools = tissue_pools(maps)
    train = SaturationTrain(b1_ut=0.7, pulse_ms=100.0, pulses=5, gap_ms=100.0, shape="gaussian")
    names = ("white_matter", "oedema", "tumour_rim")
    white, oedema, rim = (asymmetry(maps, pools, n, 3.3, train) for n in names)
    # The order of Paech 2014 at this train, which no value was chosen for.
    assert white < oedema < rim < 0
    assert pool_value("oedema", "noe_ratio") == pool_value("white_matter", "noe_ratio")


def test_a_bound_line_upfield_lowers_the_asymmetry():
    maps = patient()
    centred = {n: {"bound_ppm": 0.0} for n in maps.label_names}
    offsets = [6.0, -6.0]
    shifted = spectrum(maps, tissue_pools(maps, solutes=[]), offsets)
    even = spectrum(maps, tissue_pools(maps, solutes=[], values=centred), offsets)
    assert float(shifted[1] - shifted[0]) < -0.01
    assert abs(float(even[1] - even[0])) < 1e-6


def test_the_overhauser_pool_is_five_lines():
    maps = patient(field_t=7.0)
    pools = tissue_pools(maps, solutes=["noe"])
    assert pools.values.shape[0] == 6 and pools.by_line().shape[0] == 14
    one = replace(pools, solutes={"noe": replace(SOLUTES["noe"], lines=())})
    train = SaturationTrain(b1_ut=0.7, pulse_ms=100.0, pulses=20)
    five, single = (spectrum(maps, p, [-1.75, -2.75], train=train) for p in (pools, one))
    # Joined, the protons dip too deep at the mean and too little at the outer lines.
    assert float(five[1]) > float(single[1]) + 0.005 and float(five[0]) < float(single[0]) - 0.002


def pool_value(name, quantity):
    return next(r["value"] for r in pool_table() if (r["name"], r["quantity"]) == (name, quantity))


@pytest.mark.parametrize("device", DEVICES)
def test_magnetisation_left_inverted_is_seen_inverted(device):
    maps = patient(device=device)
    # One pulse of about 180 degrees on resonance.
    flip = SaturationTrain(b1_ut=11.7, pulse_ms=1.0)
    scan = acquire_cest(maps, tissue_pools(maps), SCANNER, train=flip, offsets_ppm=[-300.0, 0.0],
                        readout=EPI, noise_seed=None)  # fmt: skip
    x = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(scan.kspace, (-2, -1))), (-2, -1))
    inside = scan.weight[1] < -0.3
    assert int(inside.sum()) > 50
    ratio = (x[1] * x[0].conj()).sum(0).real / x[0].abs().square().sum(0)
    want = scan.weight[1] / scan.weight[0]
    assert float((ratio - want)[inside].abs().median()) < 0.05


def test_scans_of_consecutive_seeds_share_no_noise():
    maps = patient()
    pools = tissue_pools(maps)
    run = lambda seed: acquire_cest(maps, pools, SCANNER, train=CEST, offsets_ppm=[-300.0, -300.0],  # noqa: E731
                                    readout=EPI, noise_seed=seed).kspace  # fmt: skip
    quiet, first, second = run(None), run(4), run(5)
    noise = torch.stack([k - quiet for k in (first, second)]).flatten(0, 1)
    for a in range(4):
        for b in range(a):
            alike = (noise[a] * noise[b].conj()).sum().abs() / noise[a].abs().square().sum()
            assert float(alike) < 0.1, (a, b)


@pytest.mark.parametrize("readout", [EPI, replace(GRE, tr_ms=2600.0, lines=range(8, 24))])
def test_the_noise_level_is_that_of_the_drawn_noise(readout):
    maps = patient()
    run = lambda seed: acquire_cest(maps, tissue_pools(maps), SCANNER, train=CEST,  # noqa: E731
                                    offsets_ppm=[-300.0, 3.5], readout=readout,
                                    noise_seed=seed)  # fmt: skip
    quiet, noisy = run(None), run(4)
    assert (quiet.noise_std == noisy.noise_std).all() and quiet.noise_std.shape == (2, N)
    read = quiet.sampled.any(1).numpy()
    assert ((quiet.noise_std > 0) == read).all()
    level = torch.from_numpy(quiet.noise_std[:, None, read, None])
    unit = torch.view_as_real(noisy.kspace - quiet.kspace)[:, :, read].double()
    assert abs(float((unit / level[..., None]).std()) - 1.0) < 0.05


def test_every_value_says_where_it_is_from():
    rows = pool_table()
    assert {r["status"] for r in rows} == {"source", "derived", "assumption"}
    assert all("doi:" in r["reference"] for r in rows if r["status"] != "assumption")
    at = {(r["name"], r["quantity"]): r["value"] for r in rows}
    white = at["white_matter", "bound_ratio"]
    assert at["ms_enhancing", "bound_ratio"] < at["ms_lesion", "bound_ratio"] < white
    assert at["tumour_rim", "bound_ratio"] < at["oedema", "bound_ratio"] < white
    assert at["tumour_rim", "amide_ratio"] > at["white_matter", "amide_ratio"]


def test_unknown_tissue_field_and_names_are_refused():
    maps = patient()
    names = ("somewhere", *maps.label_names[1:])
    with pytest.raises(ValueError, match="no exchange values are known for .*somewhere"):
        tissue_pools(replace(maps, label_names=names, pd=maps.pd + 1.0))
    low = patient(field_t=0.3)
    with pytest.raises(ValueError, match="extrapolate"):
        tissue_pools(low)
    assert tissue_pools(low, extrapolate=True).record["field_status"] == "extrapolated"
    for kw, says in [({"solutes": ["water"]}, "unknown solutes"),
                     ({"values": {"white_matter": {"size": 1.0}}}, "unknown quantities"),
                     ({"values": {"white_matter": {"bound_rate": -1.0}}}, "not be negative"),
                     ({"values": {"white_matter": {"bound_ppm": float("nan")}}}, "be finite"),
                     ({"lineshape": "box"}, "unknown lineshape 'box'; known"),
                     ({"values": {"moon": {}}}, "unknown label")]:  # fmt: skip
        with pytest.raises(ValueError, match=says):
            tissue_pools(maps, **kw)


@pytest.mark.parametrize(
    ("field", "b1", "near"), [(3.0, 1.9, 2.0), (7.0, 0.6, 0.5), (1.5, 1.0, None)]
)
def test_a_cest_scan_says_how_far_its_asymmetry_is_from_people(field, b1, near):
    maps = patient(field_t=field)
    kw = {"train": SaturationTrain(b1_ut=b1, pulse_ms=50.0), "readout": EPI, "noise_seed": None}
    scanner = ScannerCondition(field, 1, coil_seed=1)
    check = {
        t: acquire_cest(
            maps, tissue_pools(maps, solutes=(), table=t), scanner, offsets_ppm=[300.0, 3.5], **kw
        ).record["asymmetry_check"]
        for t in ("standard", "noe_liu_2013")
    }
    assert check["standard"]["quantitative"] is False
    at = check["standard"]["nearest"]
    assert (at and at["b1_ut"]) == near
    if near:
        assert at["simulated"] != check["noe_liu_2013"]["nearest"]["simulated"]
    own = tissue_pools(maps, solutes=(), values={"white_matter": {"bound_ratio": 0.1}})
    for pools in (own, replace(own, record={}), replace(own, record={"table": "mine"})):
        scan = acquire_cest(maps, pools, scanner, offsets_ppm=[300.0, 3.5], **kw)
        assert scan.record["asymmetry_check"] == {"quantitative": False, "nearest": None}
    mt = acquire_mt(maps, tissue_pools(maps, solutes=()), scanner, offset_hz=2000.0, **kw)
    assert "asymmetry_check" not in mt.record
