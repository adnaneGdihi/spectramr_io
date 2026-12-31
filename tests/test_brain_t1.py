"""The brain T1 of one published method at 3 T, as an option of the patient. SIMULATED data."""

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.contrast_signal import Contrast, signal
from spectramr_io.published_values import BRAIN_T1, brain_t1_scale

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def brain(device="cpu", disease="healthy", **kw):
    spec = pt.PatientSpec("brain", disease, 3, **kw)
    return pt.render_patient(spec, matrix=64, fov_mm=220.0, field_t=3.0, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_the_scale_brings_the_brain_to_the_published_t1_and_nothing_else(device):
    old, new = brain(device), brain(device, tissue_scale=brain_t1_scale())
    held = {"white_matter": 832.0, "cortical_grey": 1331.0, "deep_grey": 1331.0}
    changed = torch.zeros_like(old.pd, dtype=torch.bool)
    for p in BRAIN_T1:
        at = old.labels == old.label_names.index(p.tissue)
        assert bool(at.any())
        ratio = new.t1_ms[at] / old.t1_ms[at]
        assert torch.allclose(ratio, torch.full_like(ratio, p.value / held[p.tissue]), rtol=1e-5)
        changed |= at
    assert torch.equal(new.t1_ms[~changed], old.t1_ms[~changed])
    for name in ("t2_ms", "pd", "adc", "ppm", "labels"):
        assert torch.equal(getattr(new, name), getattr(old, name))


def test_a_lesion_follows_its_host():
    kw = {"severity": 0.6}
    old = brain(disease="tumour", **kw)
    new = brain(disease="tumour", tissue_scale=brain_t1_scale(), **kw)
    at = old.labels == old.label_names.index("tumour_rim")
    assert bool(at.any())
    assert torch.allclose(new.t1_ms[at] / old.t1_ms[at], torch.tensor(838 / 832), rtol=1e-5)


def test_grey_matter_is_darker_in_a_fluid_suppressed_train():
    flair = Contrast("fast_spin_echo", 11000.0, 125.0, ti_ms=2800.0, etl=30, esp_ms=9.6)
    ratios = []
    for white, grey in ((832.0, 1331.0), (838.0, 1607.0)):
        s = signal(flair, torch.tensor([white, grey]), torch.tensor([79.6, 110.0]))
        ratios.append(float(s[1] / s[0]) * 0.86 / 0.77)
    assert ratios[0] - ratios[1] > 0.15


@pytest.mark.parametrize("field", [1.5, 7.0, 0.064])
def test_another_field_is_refused(field):
    with pytest.raises(ValueError, match="3 T"):
        brain_t1_scale(field)
