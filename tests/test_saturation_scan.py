"""Magnetisation transfer and CEST scans of the twin: which side the spectrum dips on, B0, the lesion
ratio, the single-pool scan as a limit, undersampling, and what is refused."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.saturation_scan import (
    Readout,
    SaturationTrain,
    acquire_cest,
    acquire_mt,
    prepared,
)
from spectramr_io.scanner_errors import Motion, ScannerErrors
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


def spectrum(maps, pools, offsets, b0_hz=0.0, label="white_matter"):
    scanner = replace(SCANNER, b0_hz=b0_hz)
    w = prepared(maps, pools, scanner, CEST, [(o, CEST.b1_ut) for o in offsets], tr_ms=5000.0,
                 flip_deg=90.0, steady=True)  # fmt: skip
    return mean_of(maps, w, label)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solute", sorted(SOLUTES))
def test_each_solute_dips_on_its_own_side(device, solute):
    maps = patient(device=device)
    ppm = SOLUTES[solute].ppm
    none = {n: {"bound_ratio": 0.0} for n in maps.label_names}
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
    code = readout.encoding(maps)
    out = play(code.sequence, maps, SCANNER, matrix=(N, N), noise_seed=9)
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


def test_the_asymmetry_of_the_tumour_lies_above_white_matter():
    maps = patient("tumour")
    offsets = [-300.0, 3.5, -3.5]
    asym = lambda z: float((z[2] - z[1]) / z[0])  # noqa: E731
    pools = tissue_pools(maps)
    white, rim = (
        asym(spectrum(maps, pools, offsets, label=n)) for n in ("white_matter", "tumour_rim")
    )
    assert rim > white + 0.005
    same = {"tumour_rim": {"amide_ratio": float(pool_value("white_matter", "amide_ratio"))}}
    without = asym(spectrum(maps, tissue_pools(maps, values=same), offsets, label="tumour_rim"))
    assert without < rim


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
    leg = pt.render_patient(pt.PatientSpec("abdomen", "healthy", 1), matrix=N, fov_mm=320.0,
                            field_t=3.0)  # fmt: skip
    with pytest.raises(ValueError, match="no exchange values are known for .*liver"):
        tissue_pools(leg)
    low = patient(field_t=0.3)
    with pytest.raises(ValueError, match="extrapolate"):
        tissue_pools(low)
    assert tissue_pools(low, extrapolate=True).record["field_status"] == "extrapolated"
    for kw, says in [({"solutes": ["water"]}, "unknown solutes"),
                     ({"values": {"white_matter": {"size": 1.0}}}, "unknown quantities"),
                     ({"values": {"white_matter": {"bound_rate": -1.0}}}, "not negative"),
                     ({"values": {"moon": {}}}, "unknown label")]:  # fmt: skip
        with pytest.raises(ValueError, match=says):
            tissue_pools(maps, **kw)


def test_unsupported_scans_are_refused_by_name():
    maps = patient()
    pools = tissue_pools(maps)
    ok = {"train": MT, "offset_hz": 2000.0, "readout": GRE, "noise_seed": None}
    moving = replace(
        SCANNER, errors=ScannerErrors(motion=Motion([[0.0] * 3, [1.0] * 3], [[0.0] * 3] * 2))
    )
    long = replace(MT, pulse_ms=40.0)
    for args, kw, says in [
        ((maps, pools, SCANNER), {"offset_hz": 0.0}, "off the water line"),
        ((maps, pools, SCANNER), {"train": long}, "do not fit in the"),
        ((maps, pools, moving), {}, "motion of the scanner is not served"),
        ((maps, replace(pools, field_t=7.0), SCANNER), {}, "the pools are of 7.0 T"),
        ((maps, replace(pools, values=pools.values[:, 1:]), SCANNER), {}, "pools.values must be"),
        ((maps, replace(pools, lineshape="box"), SCANNER), {}, "unknown lineshape"),
    ]:
        with pytest.raises(ValueError, match=says):
            acquire_mt(*args, **(ok | kw))
    for make, says in [
        (lambda: replace(MT, shape="sinc"), "unknown shape"),
        (lambda: replace(MT, gap_ms=1.0), "more than one pulse"),
        (lambda: replace(MT, b1_ut=0.0), "b1_ut must be positive"),
        (lambda: replace(GRE, family="spiral"), "unknown family"),
        (lambda: replace(EPI, sequence={"dummies": 3}), "takes no dummies"),
        (lambda: replace(GRE, lines=[1, 1]), "distinct"),
    ]:
        with pytest.raises(ValueError, match=says):
            make()
