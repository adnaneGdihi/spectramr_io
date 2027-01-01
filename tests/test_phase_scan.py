"""``acquire_phase`` and ``field_separation``: what a scan shows, and what comes back out of it."""

import functools
import math

import pytest
import torch
from spectramr_io.field_separation import echo_frequency, invariant_field, separate_fields
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.phase_phantom import draw_inclusions, phase_phantom
from spectramr_io.phase_scan import IN_PLANE, acquire_phase, measured_shift, separate_phase
from spectramr_io.scanner_fields import b0_harmonics, positions
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
MATRIX, FOV, TE = (64, 64), (200.0, 200.0), (5.0, 7.5)


def patterns(device="cpu"):
    where = positions(MATRIX, MATRIX, FOV, device=device)
    return torch.stack([b0_harmonics(where, {h: 1.0}, radius_mm=80.0) for h in IN_PLANE]).double()


@functools.cache
def scans(device):
    """The same phantom on four scanners of random shims: ``(fields, scans, combined images, mask)``."""
    bath, held = draw_inclusions(11, fov_mm=FOV, air_share=0.0, chi_ppm=(-0.6, 0.6))
    gen, fields, out, images = torch.Generator().manual_seed(0), (0.5, 1.0, 1.5, 3.0), [], []
    for field_t in fields:
        maps = phase_phantom(
            bath, held, matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, field_t=field_t, device=device
        )
        where = positions((128, 128), MATRIX, FOV, device=device)
        size = (20 * torch.randn(len(IN_PLANE), generator=gen)).tolist()
        shim = b0_harmonics(where, dict(zip(IN_PLANE, size, strict=True)), radius_mm=80.0).float()
        scanner = ScannerCondition(field_t, 1, coil_seed=None, b0_hz=shim, snr0=200.0)
        seq = parsed_sequence(
            "dixon", ideal_spoiling=True, matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, tr_ms=40.0, te_ms=TE,
            flip_deg=20.0, dwell_us=10, dummies=4,
        )  # fmt: skip
        scan = acquire_phase(play, seq, maps, scanner, matrix=MATRIX, noise_seed=None)
        k = torch.fft.ifftshift(scan.kspace[:, 0], dim=(-2, -1))
        images.append(torch.fft.fftshift(torch.fft.ifft2(k, norm="ortho"), dim=(-2, -1)))
        out.append(scan)
    inside = torch.nn.functional.avg_pool2d(maps.pd[None], 2)[0] > 0.55
    return fields, out, torch.stack(images), inside


@pytest.mark.parametrize("device", DEVICES)
def test_the_parts_add_up_to_the_phase_of_the_image(device):
    _, out, images, inside = scans(device)
    for scan, image in zip(out, images, strict=True):
        assert scan.kspace.shape == (2, 1, *MATRIX) and scan.kspace.device.type == device
        assert scan.tau_s == pytest.approx([t * 1e-3 for t in TE], abs=2e-5)
        left = image * torch.polar(
            torch.ones_like(scan.truth.tissue_phase),
            -scan.truth.tissue_phase - scan.truth.scanner_phase,
        )
        assert float(left.angle()[:, inside].abs().median()) < 0.02
        want = -2 * math.pi * scan.tau_s[1] * scan.truth.scanner_hz[inside]
        torch.testing.assert_close(scan.truth.scanner_phase[1][inside], want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_the_field_of_the_object_is_found_where_the_scanners_are_known(device):
    fields, out, images, inside = scans(device)
    known = torch.stack([s.truth.scanner_phase for s in out])
    noise = images[:, 0].abs().amax((-2, -1), keepdim=True).expand(-1, *MATRIX) * 0.01
    found = invariant_field(
        images,
        noise,
        field_t=fields,
        tau_s=[s.tau_s for s in out],
        known=known,
        mask=inside,
        max_ppm=2.0,
    )
    error = (found.ppm - out[0].truth.tissue_ppm)[inside].abs()
    assert float(error.median()) < 0.004 and float(error.quantile(0.9)) < 0.02
    raw, known_removed, corrected = (
        float(v[inside].median())
        for v in (found.spread_measured, found.spread_known_removed, found.spread_corrected)
    )
    assert raw > 0.3 > 5 * corrected and corrected < 0.03 and known_removed < raw
    assert not found.ppm[~inside].any()
    assert found.held_out_ppm.shape == (4, *MATRIX)


def frequencies(device):
    """``(fields, Hz on each scanner, patterns, mask, the object's ppm)`` with shims made of the patterns alone."""
    fields, out, _, inside = scans(device)
    h, gen = patterns(device), torch.Generator().manual_seed(3)
    shim = 20 * torch.randn(len(fields), len(IN_PLANE), generator=gen, dtype=torch.float64)
    a = GAMMA_MHZ_T * torch.tensor(fields, device=device)[:, None, None]
    ppm = out[0].truth.tissue_ppm.double()
    return fields, a * ppm + torch.einsum("sk,kyx->syx", shim.to(device), h), h, inside, ppm


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count", [1, 4])
def test_unknown_shims_are_found_up_to_a_field_that_looks_like_one(device, count):
    fields, hz, h, inside, ppm = frequencies(device)
    flat = torch.ones_like(hz)[-count:]
    tissue, shim = separate_fields(hz[-count:], flat, field_t=fields[-count:], basis=h, mask=inside)
    p = h[:, inside].T
    rough = ppm[inside] - p @ torch.linalg.lstsq(p, ppm[inside][:, None]).solution[:, 0]
    torch.testing.assert_close(tissue[inside].double(), rough, atol=1e-5, rtol=1e-4)
    assert float(rough.abs().max()) > 0.1
    # What the two parts say together is what was measured.
    again = GAMMA_MHZ_T * fields[-1] * tissue + shim[-1]
    torch.testing.assert_close(again[inside].double(), hz[-1][inside], atol=1e-3, rtol=1e-4)


def test_no_number_of_scanners_places_a_smooth_field():
    fields, hz, h, inside, _ = frequencies("cpu")
    smooth = 0.3 * h[1] - 0.2 * h[4]
    more = hz + GAMMA_MHZ_T * torch.tensor(fields)[:, None, None] * smooth
    a, b = (
        separate_fields(v, torch.ones_like(v), field_t=fields, basis=h, mask=inside)
        for v in (hz, more)
    )
    torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-4)
    gain = (b[1] - a[1])[-1].double()
    torch.testing.assert_close(gain, GAMMA_MHZ_T * fields[-1] * smooth, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_the_frequency_of_two_echoes_has_the_sign_of_the_simulator(device):
    fields, out, images, inside = scans(device)
    hz = echo_frequency(images, [s.tau_s for s in out])
    want = out[1].truth.tissue_ppm * GAMMA_MHZ_T * fields[1] + out[1].truth.scanner_hz
    assert float((hz[1] - want)[inside].abs().median()) < 1.0 < float(want[inside].abs().median())


@pytest.mark.parametrize("device", DEVICES)
def test_one_scan_gives_its_parts_but_for_a_smooth_field(device):
    _, out, _, inside = scans(device)
    for scan, field_t in zip(out, (0.5, 1.0, 1.5, 3.0), strict=True):
        coils = torch.ones(1, *MATRIX, dtype=torch.complex64, device=device)
        found = separate_phase(scan.kspace, coils, tau_s=scan.tau_s, field_t=field_t, fov_mm=FOV)
        whole = scan.truth.tissue_phase + scan.truth.scanner_phase
        error = (found.tissue_phase + found.scanner_phase - whole)[:, inside].abs()
        assert float(error.median()) < 0.05
        error = (found.scanner_hz - scan.truth.scanner_hz)[inside].abs().mean()
        assert float(error) < 0.1 * float(scan.truth.scanner_hz[inside].abs().mean())


def test_the_measured_shift_is_that_of_object_and_scanner():
    fields, out, images, inside = scans("cpu")
    ppm, seen = measured_shift(images[2], out[2].tau_s, fields[2])
    want = out[2].truth.tissue_ppm + out[2].truth.scanner_hz / (GAMMA_MHZ_T * fields[2])
    assert float((ppm - want)[inside & seen].abs().median()) < 0.01
    assert not ppm[~seen].any() and seen[inside].float().mean() > 0.9


def test_a_sequence_without_echoes_is_refused():
    bath, held = draw_inclusions(1, fov_mm=FOV)
    maps = phase_phantom(bath, held, matrix=MATRIX, fov_mm=FOV, slice_mm=5.0, field_t=1.5)
    seq = parsed_sequence(
        "gradient_echo",
        matrix=MATRIX,
        fov_mm=FOV,
        slice_mm=5.0,
        tr_ms=40.0,
        te_ms=5.0,
        flip_deg=20.0,
    )
    with pytest.raises(ValueError, match="no label ECO"):
        acquire_phase(
            play,
            seq,
            maps,
            ScannerCondition(1.5, 1, coil_seed=None),
            matrix=MATRIX,
            noise_seed=None,
        )


def test_what_does_not_fit_together_is_refused():
    z, flat = torch.ones(2, 2, 4, 4, dtype=torch.complex64), torch.ones(2, 4, 4)
    mask, phase = torch.ones(4, 4, dtype=torch.bool), torch.zeros(2, 2, 4, 4)
    given = {"field_t": (1.0, 3.0), "tau_s": [TE, TE], "known": phase, "mask": mask}
    with pytest.raises(ValueError, match="at least two scans"):
        invariant_field(z[:1], flat[:1], **given | {"known": phase[:1]})
    with pytest.raises(ValueError, match="shape of images"):
        invariant_field(z, flat[:1], **given)
    with pytest.raises(ValueError, match="step_ppm < max_ppm"):
        invariant_field(z, flat, **given, max_ppm=0.001)
    with pytest.raises(ValueError, match="1 voxels for 6 patterns"):
        one = torch.zeros(4, 4, dtype=torch.bool)
        one[1, 1] = True
        separate_fields(flat, flat, field_t=(1.0, 3.0), basis=torch.ones(6, 4, 4), mask=one)
