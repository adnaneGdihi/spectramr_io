"""Both twins together: what a played diffusion spin echo shows of a stroke. SIMULATED."""

import pytest
import torch
from _twin_helpers import image, sequence
from spectramr_io import patient_twin as pt
from spectramr_io.scanner_twin import ScannerCondition, scan

N = 96


def _played(maps, b_value):
    seq = sequence(ny=N, nx=N, b_value=b_value, dummies=8, slice_mm=maps.slice_mm)
    out = scan(seq, maps, ScannerCondition(3.0, 4, coil_seed=0), noise_seed=None)
    coils = out.coil_maps.numpy()
    k = torch.zeros_like(out.kspace).index_copy_(1, out.line_index, out.kspace)
    return torch.from_numpy(abs((coils.conj() * image(k.numpy())).sum(0))), out.b_value


def _pool(t):
    return torch.nn.functional.avg_pool2d(t[None, None].float(), 2)[0, 0]


@pytest.mark.parametrize(
    ("stage", "hours", "b0", "b1000", "adc"),
    [
        ("acute", 3.0, (0.95, 1.12), (1.3, 3.0), (0.55, 0.61)),
        ("chronic", None, (1.5, 3.0), (1.1, 3.0), (1.3, 2.0)),
    ],
)
def test_stroke_against_mirrored_white_matter(stage, hours, b0, b1000, adc):
    spec = pt.PatientSpec(
        "brain", "stroke", 3, stage=stage, hours=hours, territory="MCA", severity=0.8
    )
    maps = pt.render_patient(spec, matrix=N, fov_mm=224.0, field_t=3.0)
    white = _pool(maps.labels == maps.label_names.index("white_matter")) >= 0.999
    mirror = lambda m: torch.roll(torch.flip(m, (-1,)), 1, -1)  # noqa: E731
    lesion = (_pool(maps.lesion) >= 0.999) & mirror(white)
    host = mirror(lesion) & white & (_pool(maps.lesion) == 0)
    assert lesion.sum() > 20 and host.sum() > 20
    (low, b_low), (high, b_high) = _played(maps, 0.0), _played(maps, 1000.0)
    ratio = lambda s: float(s[lesion].mean() / s[host].mean())  # noqa: E731
    assert b0[0] <= ratio(low) <= b0[1]
    assert b1000[0] <= ratio(high) <= b1000[1]
    measured = torch.log(low / high) / (b_high - b_low)
    assert adc[0] <= float(measured[lesion].median() / measured[host].median()) <= adc[1]
