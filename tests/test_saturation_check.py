"""What saturation scans refuse, with a patient and from a configuration alone."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import dispatch
from spectramr_io import patient_twin as pt
from spectramr_io.saturation_scan import (
    Readout,
    SaturationTrain,
    acquire_mt,
    check_saturation,
)
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_pools import tissue_pools

N = 32
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
MT = SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian")
GRE = Readout(
    "gradient_echo", (N, N), tr_ms=40.0, te_ms=8.0, flip_deg=8.0, sequence={"dummies": 60}
)
EPI = Readout("echo_planar", (N, N), tr_ms=5000.0, te_ms=40.0, flip_deg=90.0)
CONFIG = {
    "train": MT, "readout": GRE, "scanner": SCANNER, "offset_hz": 2000.0, "field_t": 3.0,
    "fov_mm": (220.0, 220.0), "slice_mm": 5.0,
}  # fmt: skip


def patient():
    return pt.render_patient(
        pt.PatientSpec("brain", "healthy", 5), matrix=N, fov_mm=220.0, field_t=3.0
    )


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
        ((maps, pools, moving), {}, "motion within an image is not served"),
        ((maps, replace(pools, field_t=7.0), SCANNER), {}, "the pools are of 7.0 T"),
        ((maps, replace(pools, values=pools.values[:, 1:]), SCANNER), {}, "pools.values must be"),
        ((maps, pools, SCANNER), {"speed": 1}, "unknown options .'speed'"),
        ((maps, pools, SCANNER), {"method": "fast"}, "unknown method"),
        ((maps, pools, replace(SCANNER, field_t=7.0)), {}, "differs from maps.field_t"),
    ]:
        with pytest.raises(ValueError, match=says):
            acquire_mt(*args, **(ok | kw))
    for make, says in [
        (lambda: replace(pools, lineshape="box"), "unknown lineshape"),
        (lambda: replace(MT, shape="sinc"), "unknown shape"),
        (lambda: replace(MT, gap_ms=1.0), "more than one pulse"),
        (lambda: replace(MT, b1_ut=0.0), "b1_ut must be positive"),
        (lambda: replace(GRE, family="spiral"), "unknown family"),
        (lambda: replace(EPI, sequence={"dummies": 3}), "takes no dummies"),
        (lambda: replace(EPI, sequence={"tr_ms": 700.0}), "must not hold .'tr_ms'"),
        (lambda: replace(GRE, sequence={"flip_deg": 5.0}), "must not hold .'flip_deg'"),
        (lambda: replace(GRE, lines=[1, 1]), "distinct"),
    ]:
        with pytest.raises(ValueError, match=says):
            make()


def test_a_configuration_is_judged_without_a_patient(monkeypatch):
    solved, maps = [], patient()
    monkeypatch.setattr(dispatch, "op", lambda *a, **k: solved.append(a))
    _, images = check_saturation(**CONFIG, patient=pt.PatientSpec("brain", "tumour", 0))
    assert [a for _, a in images] == [0.0, 5.0] and images[0][0] == pytest.approx(15.66, abs=0.01)
    moving = ScannerErrors(motion=Motion([[0.0] * 3, [1.0] * 3], [[0.0] * 3] * 2))
    for kw, says in [
        ({"train": replace(MT, pulse_ms=40.0)}, "do not fit in the"),
        ({"train": replace(MT, delay_ms=25.0)}, "do not fit in the"),
        ({"offset_hz": 0.0}, "off the water line"),
        ({"offsets_ppm": [3.5]}, "either offset_hz or offsets_ppm"),
        ({"offset_hz": None, "offsets_ppm": []}, "finite offsets"),
        ({"field_t": 7.0}, "the scanner is of 3.0 T"),
        ({"field_t": 0.3, "scanner": replace(SCANNER, field_t=0.3)}, "extrapolate=True"),
        ({"field_t": None}, "needs maps, or field_t"),
        ({"solutes": ["water"]}, "unknown solutes"),
        (
            {"patient": pt.PatientSpec("breast", "breast_cancer", 0)},
            "no exchange values are known for .*breast_cancer",
        ),
        ({"lineshape": "box"}, "unknown lineshape"),
        ({"values": {"white_matter": {"size": 1.0}}}, "unknown quantities"),
        (
            {"patient": pt.PatientSpec("brain", "stroke", 0), "measured": ["bound_ratio"]},
            "'stroke'",
        ),
        ({"scanner": replace(SCANNER, errors=moving)}, "motion within an image is not served"),
        ({"readout": replace(GRE, flip_deg=200.0)}, "flip"),
        ({"noise_seed": -1}, "noise_seed must be"),
        ({"poses": [[0.0, 0.0, 0.0]]}, "each of the 2 images"),
        ({"poses": [[0.0] * 3, [0.0, float("inf"), 0.0]]}, "must be finite"),
        ({"maps": maps}, "are those of the maps"),
    ]:
        with pytest.raises(ValueError, match=says):
            check_saturation(**(CONFIG | kw))
    assert not solved


def test_the_check_and_the_scan_refuse_alike():
    maps = patient()
    short = replace(EPI, tr_ms=100.0)
    train = SaturationTrain(b1_ut=1.0, pulse_ms=95.0)
    given = {"train": train, "readout": short, "offset_hz": 2000.0}
    says = []
    for run in (
        lambda: acquire_mt(maps, tissue_pools(maps), SCANNER, noise_seed=None, **given),
        lambda: check_saturation(maps=maps, scanner=SCANNER, **given),
        lambda: check_saturation(**(CONFIG | given | {"slice_mm": float(maps.slice_mm)})),
    ):
        with pytest.raises(ValueError, match="do not fit in the") as raised:
            run()
        says.append(str(raised.value))
    assert says[0] == says[1] == says[2]
