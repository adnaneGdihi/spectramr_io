"""The library's float32 and complex64 products stay exact where a training allows TF32 or autocasts.
A card before Ampere has no TF32 and shows no error, so what is looked at is the setting each product
runs under."""

import contextlib
import dataclasses
import sys

import pytest
import test_flow_pose as tf
import test_scanner_closed_echo as echo
import torch
from spectramr_io import dispatch, flow_pose, nufft_3d, patient_susceptibility, scanner_tissue_sum
from spectramr_io import patient_twin as pt
from spectramr_io.flow_sum import summed
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play
from test_exact_products_scan import PKG, products
from test_flow_sum import REVERSING, ranges, scan
from test_scanner_tissue import echo_lines, head, moved, patient, put
from test_scanner_tissue_direct import NONE, direct, run
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
MODULES = (
    "flow_pose.py",
    "flow_sum.py",
    "nufft_3d.py",
    "patient_susceptibility.py",
    "scanner_at_rest.py",
    "scanner_factor.py",
    "scanner_lines.py",
    "scanner_tissue_check.py",
    "scanner_tissue_fit.py",
    "scanner_tissue_sum.py",
)
KERNELS = {"mm", "bmm", "addmm", "baddbmm", "mv", "addmv"}
SINGLE = {torch.float32, torch.complex64, torch.float16, torch.bfloat16, torch.complex32}


class Spy(TorchDispatchMode):
    """``{(module, line): exact}`` of the products of ``modules`` in single precision or less, where the
    module is None for a product that no line of these is waiting for, such as those of a gradient."""

    def __init__(self, modules=MODULES):
        super().__init__()
        self.files, self.seen = {str(PKG / m): m for m in modules}, {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        own = [a for a in args if isinstance(a, torch.Tensor)]
        if func.overloadpacket.__name__ in KERNELS and own[-1].dtype in SINGLE:
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_filename not in self.files:
                frame = frame.f_back
            at = (
                (None, 0)
                if frame is None
                else (self.files[frame.f_code.co_filename], frame.f_lineno)
            )
            exact = own[-1].dtype in (torch.float32, torch.complex64)
            exact &= not torch.backends.cuda.matmul.allow_tf32
            self.seen[at] = self.seen.get(at, True) and exact
        return func(*args, **(kwargs or {}))


def missed(seen, modules):
    """``(module, first line, last line)`` of the products under the guard in ``modules`` that did not run."""
    every = ((name, products((PKG / name).read_text())) for name in modules)
    held = {(name, a, b) for name, rows in every for _, a, b, guarded in rows if guarded}
    ran = lambda m, a, b: any(n == m and a <= at <= b for n, at in seen)  # noqa: E731
    return sorted(place for place in held if not ran(*place))


def straight(device):
    """Two lines along x, ``k`` in cycles per cell, and an object of one layer for them."""
    along = torch.arange(-4, 4) / 8.0
    k = torch.stack(
        [torch.zeros(2, 8), torch.tensor([[0.0], [0.125]]).expand(2, 8), along.expand(2, 8)]
    )
    return k.double().to(device), torch.ones(1, 1, 8, 8, dtype=torch.complex64, device=device)


def scenes(device, monkeypatch):
    shape, centre, (k, x) = (1, 8, 8), (0.0, 4.0, 4.0), straight(device)
    scanner_tissue_sum.points_of(k, shape, centre).forward(x)
    weights = torch.ones(2, 8, 1, dtype=torch.complex64, device=device)
    scanner_tissue_sum._Folded(k, shape, centre, weights, [0, 1]).samples(x[None])
    seq = echo_lines()
    still = put(dataclasses.replace(head(), errors=ScannerErrors()), device)
    turned = put(dataclasses.replace(head(), errors=ScannerErrors(motion=moved(seq))), device)
    for scanner in (still, turned):
        play(
            seq, put(patient(), device), scanner, matrix=(16, 16), noise_seed=None, method="tissues"
        )
    with monkeypatch.context() as patch:
        patch.setattr(direct, "_CELLS_OF_IMAGE", NONE)
        run(device, 0.0)
    spec = pt.PatientSpec("brain", "healthy", 3)
    size = {"matrix": 16, "fov_mm": 224.0, "field_t": 3.0, "device": device}
    patient_susceptibility.patient_b0(spec, **size)
    patient_susceptibility.volume_b0(spec, **size, slices=2, slice_mm=5.0)


def unseen(call):
    """``call`` past the spy: torch gives a wrong ``pinv`` of a complex matrix under any dispatch mode."""

    def past(*args, **kwargs):
        with _disable_current_modes():
            return call(*args, **kwargs)

    return past


def flowing(device, monkeypatch):
    """The closed form of a volume: tiles, beats, lines, a patient that moves, and an echo train."""
    for more in ({}, {"speeds": REVERSING}):
        lines, args, _ = scan(device, matrix=(4, 40, 48), **more)
        list(summed(lines, *args, args[-1][0].speed[None], **ranges(args[-1])))
    still = tf.stack(device)
    flow, seq, at = tf.flow_of(still), tf.sequence(), ScannerCondition(3.0, 2, coil_seed=1)
    turned = dataclasses.replace(at, errors=tf.moved(seq, [0.0, 0.0, 9.0], [2.0, 0.0, 0.0], 100))
    delayed = dataclasses.replace(at, errors=ScannerErrors(gradient_delay_us=(4.0, 0.0, 0.0)))
    kw = {"ideal_spoiling": True, **tf.KW}
    for few in (1, 10**9):
        with monkeypatch.context() as patch:
            patch.setattr(torch.linalg, "pinv", unseen(torch.linalg.pinv))
            patch.setattr(flow_pose, "_LINES", few)
            scan_volume(seq, still, turned, flow=flow, **kw)
    with monkeypatch.context() as patch:
        patch.setattr(torch.linalg, "pinv", unseen(torch.linalg.pinv))
        scan_volume(seq, still, delayed, flow=flow, **kw)
    beats = tuple([820.0, 700.0, 950.0] * 30)
    irregular = tf.flow_of(still, heartbeat=Heartbeat(850.0, 0.2, beats_ms=beats, before=2))
    scan_volume(seq, still, at, flow=irregular, **kw)
    scan_volume(seq, still[:1] * len(still), at, ideal_spoiling=True, **tf.KW)  # one object
    train = echo.written(refocus_deg=180.0)
    scan_volume(train, echo.layers(device), echo.scanner(device), **echo.KW)


@pytest.fixture
def training(request):
    """The two settings of a training that touch float32 products."""
    device, flags = request.param, torch.backends.cuda.matmul
    before, flags.allow_tf32 = flags.allow_tf32, True
    try:
        with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
            yield device
        assert flags.allow_tf32
    finally:
        flags.allow_tf32 = before


@pytest.mark.parametrize("training", DEVICES, indirect=True)
def test_the_guard_is_active_at_every_place(training, monkeypatch):
    with Spy() as spy:
        scenes(training, monkeypatch)
        flowing(training, monkeypatch)
    assert not [place for place, exact in spy.seen.items() if place[0] and not exact]
    assert not missed(spy.seen, MODULES)  # a place no scene reaches is not tested


@pytest.mark.parametrize("training", ["cpu"], indirect=True)
def test_the_spy_sees_a_guard_that_is_gone(training, monkeypatch):
    monkeypatch.setattr(nufft_3d, "exact_products", lambda t: contextlib.nullcontext())
    k, x = straight(training)
    points = scanner_tissue_sum.points_of(k, (1, 8, 8), (0.0, 4.0, 4.0))
    with Spy() as spy:
        points.forward(x)
    assert spy.seen and not any(spy.seen.values())
    assert dispatch.exact_products is not nufft_3d.exact_products
