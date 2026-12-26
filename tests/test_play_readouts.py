"""``play(..., readouts=...)``: the readouts it samples are bit for bit those of the whole play."""

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin, pulseq, scanner_twin, sequence_library
from spectramr_io.scanner_errors import ScannerErrors

N, FOV = 32, (224.0, 224.0)
GRE = ("gradient_echo", {"tr_ms": 30, "te_ms": 5, "flip_deg": 20, "dummies": 4})
FSE = ("fast_spin_echo", {"tr_ms": 2000, "te_ms": 64, "echo_train": 8, "echo_spacing_ms": 8})
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("concomitant", [False, True])
@pytest.mark.parametrize(
    ("protocol", "errors"),
    [
        (FSE, None),
        (GRE, None),
        (GRE, ScannerErrors(slice_profile="small_tip")),
        (GRE, ScannerErrors(eddy=((0.005, 10.0),))),
    ],
)
def test_taken_readouts_equal_those_of_the_full_play(device, protocol, errors, concomitant):
    spec = patient_twin.PatientSpec("brain", "healthy", 3)
    maps = patient_twin.render_patient(spec, matrix=N, fov_mm=224.0, field_t=3.0, device=device)
    family, options = protocol
    text = sequence_library.write_sequence(
        family, matrix=(N, N), fov_mm=FOV, slice_mm=maps.slice_mm, dwell_us=10.0, **options
    )
    seq = pulseq.read_pulseq(text.encode())
    scanner = scanner_twin.ScannerCondition(
        3.0, coil_seed=1, b0_hz=12.0, errors=errors, concomitant=concomitant, b0_axis="x"
    )
    kw = {"matrix": (N, N), "noise_seed": None, "offset_mm": 10.0}
    full = scanner_twin.play(seq, maps, scanner, **kw)
    taken = [i % 3 == 1 for i in range(len(full.samples))]
    part = scanner_twin.play(seq, maps, scanner, readouts=taken, **kw).signal
    pick = torch.tensor(taken).repeat_interleave(torch.tensor(full.samples)).to(part.device)
    assert torch.equal(torch.view_as_real(part[:, pick]), torch.view_as_real(full.signal[:, pick]))
    assert not part[:, ~pick].abs().any() and full.signal[:, ~pick].abs().any()
    with pytest.raises(ValueError, match="one bool per readout"):
        scanner_twin.play(seq, maps, scanner, readouts=taken[:-1], **kw)
