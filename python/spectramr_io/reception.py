"""What the receive coils do to each other: noise that is correlated between them and coupling that
mixes their signals. The result is SIMULATED data.

``ScannerCondition(noise_covariance=..., coil_coupling=...)`` turns the noise-free samples ``S`` and
the white noise ``n`` of a scan into ``C (S + L n)``, with ``L L^H`` the covariance and ``C`` the
coupling. Both are matrices of plain numbers, given by the caller; none is measured here.

The covariance has a mean diagonal of 1, so that ``snr0`` keeps its meaning. The coupling acts on
signal and noise alike: the noise that is received has the covariance ``C L L^H C^H``.

The other fields of :data:`FIELDS` act in the same place, in the order in which a sample meets them: the shift and phase of the
``echo``, the ``receive_band`` on the noise (and on the signal if asked for), the coupling, then ``interference`` as it is
received.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import wraps
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.echo_error import echoed
from spectramr_io.interference import picked_up
from spectramr_io.readout_clock import read_clock
from spectramr_io.receive_band import coloured, received

__all__ = ["coil_matrix", "coupled", "covariance_factor", "sum_of_plays", "white", "with_reception"]

#: The fields of ``ScannerCondition`` that act between the magnetisation and the converter.
FIELDS = ("noise_covariance", "coil_coupling", "receive_band", "interference", "echo")
#: The scans that serve them, for the refusal of all others.
SERVED = "scan, play, play_volume and scan_volume"


def coil_matrix(name: str, rows: Any) -> tuple[tuple[complex, ...], ...] | None:
    """``rows``, square, as nested tuples of complex numbers. An entry is a number or a pair
    ``[real, imaginary]``, as a configuration file holds it."""
    import numpy as np

    if rows is None:
        return None

    def entry(v: Any) -> complex:
        return complex(*v) if isinstance(v, (list, tuple)) else complex(v)

    try:
        out = tuple(tuple(entry(v) for v in row) for row in rows)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must hold rows of numbers or [real, imaginary] pairs") from error
    if not out or any(len(row) != len(out) for row in out):
        raise ValueError(f"{name} must be square, one row a coil")
    if not np.isfinite(np.array(out)).all():
        raise ValueError(f"{name} holds a non-finite value")
    return out


def covariance_factor(rows: Any) -> Any:
    """The lower ``L`` complex128 with ``L L^H`` the covariance ``rows``, checked."""
    import numpy as np

    matrix = np.array(coil_matrix("noise_covariance", rows))
    if not np.allclose(matrix, matrix.conj().T, atol=1e-6):
        raise ValueError("noise_covariance must equal its conjugate transpose")
    if not np.linalg.eigvalsh(matrix)[0] > 0:
        raise ValueError("noise_covariance must be positive definite")
    if abs(np.trace(matrix).real / len(matrix) - 1.0) > 1e-2:
        raise ValueError(
            "noise_covariance must have a mean diagonal of 1: snr0 sets the size of the noise"
        )
    return np.linalg.cholesky(matrix)


def checked(scanner: Any) -> None:
    """Refuses matrices of ``scanner`` that do not fit its coils."""
    import numpy as np

    n = int(scanner.n_coils)
    for name in ("noise_covariance", "coil_coupling"):
        rows = getattr(scanner, name)
        if rows is not None and len(rows) != n:
            raise ValueError(f"{name} needs {n} rows, one a coil, got {len(rows)}")
    if scanner.noise_covariance is not None:
        covariance_factor(scanner.noise_covariance)
    if scanner.coil_coupling is not None and np.linalg.cond(np.array(scanner.coil_coupling)) > 1e6:
        raise ValueError("coil_coupling is singular: some coils would receive nothing of their own")


def _mixed(matrix: Any, signal: Any) -> Any:
    """``matrix`` over the first axis of ``signal`` (complex64), summed in double precision."""
    import torch

    on = torch.as_tensor(matrix, dtype=torch.complex128, device=signal.device)
    with exact_products(signal):
        out = on @ signal.flatten(1).to(torch.complex128)
    return out.to(torch.complex64).view(signal.shape)


def coupled(scanner: Any, coils: Any) -> Any:
    """``coils`` ``(coil, ...)`` as the coupling of ``scanner`` leaves them."""
    return coils if scanner.coil_coupling is None else _mixed(scanner.coil_coupling, coils)


def white(size: tuple[int, int], level: Any, seed: int | None, on: Any, threads: Any = None) -> Any:
    """``size`` ``(coil, sample)`` complex64 draws of the engine's noise on the device ``on``, alike on every
    backend. ``level`` is the standard deviation of a component, a number or one per sample."""
    import torch

    from spectramr_io import dispatch

    zeros = torch.zeros(size, dtype=torch.complex64, device=on)
    levels = torch.as_tensor(level, dtype=torch.float32, device=on).expand(size[1]).contiguous()
    return dispatch.op("scanner_twin:noise", zeros, levels, seed=seed, threads=threads)


def _noise_of(out: Any, seed: int, threads: int | None) -> Any:
    """The independent noise of ``out``, shaped as its samples: the draws of the scan itself."""
    import numpy as np
    import torch

    from spectramr_io.scanner_twin import Scan, _sample_noise

    if not isinstance(out, Scan):
        level = _sample_noise(out)
        return white(tuple(out.signal.shape), level, seed, out.signal.device, threads)
    # By (pass, coil, row, sample), so that an undersampled file has the noise of its rows.
    rows = out.line_index.cpu().numpy()
    seen: dict[int, int] = {}
    passes = np.array([seen.update({r: seen.get(r, -1) + 1}) or seen[r] for r in rows.tolist()])
    n, _, nx = out.kspace.shape
    shape = (int(passes.max()) + 1, n, out.coil_maps.shape[-2], nx)
    device = out.kspace.device
    drawn = white((1, math.prod(shape)), float(out.noise_std), seed, device, threads).view(shape)
    of_pass, of_row = (torch.from_numpy(v).to(device) for v in (passes, rows))
    return drawn[of_pass, :, of_row].movedim(0, 1).contiguous()


def with_reception(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A scan ``(seq, maps or layers, scanner, *, noise_seed, ...)`` that serves :data:`FIELDS` of the scanner; ``name`` is
    the field of its result that holds the samples. The scan itself runs without any of them, without noise and
    without converter."""

    def wrap(run: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(run)
        def scanned(seq: Any, maps: Any, scanner: Any, *args: Any, **kw: Any) -> Any:
            if not _asked(scanner):
                return run(seq, maps, scanner, *args, **kw)
            return _received(name, run, seq, maps, scanner, *args, **kw)

        return scanned

    return wrap


def sum_of_plays(
    run: Callable[..., Any], seq: Any, maps: Any, parts: Sequence[Any], scanner: Any, *, noise_seed: int | None,
    name: str = "signal", **kw: Any,
) -> Any:  # fmt: skip
    """What ``run`` returns for ``maps``, played as ``parts`` that add up to them: the coils, the interference, the noise and
    the converter of ``scanner`` come once. ``name`` is the field of the result that holds the samples."""
    from spectramr_io.scanner_twin import _convert

    @with_reception(name)
    def whole(seq: Any, maps: Any, scanner: Any, *, noise_seed: int | None, **kw: Any) -> Any:
        exact = replace(scanner, digitiser=None)
        first, *others = parts
        out = run(seq, first, exact, noise_seed=noise_seed, **kw)
        # Without a reception to serve, ``name`` may have been left to its default by a caller that does not know ``run``.
        field = "kspace" if hasattr(out, "kspace") else "signal"
        total = getattr(out, field)
        for part in others:
            total = total + getattr(run(seq, part, exact, noise_seed=None, **kw), field)
        return _convert(replace(out, **{field: total}), scanner)

    return whole(seq, maps, scanner, noise_seed=noise_seed, **kw)


def _received(name: str, run: Any, seq: Any, maps: Any, scanner: Any, *args: Any, **kw: Any) -> Any:
    import numpy as np

    from spectramr_io.scanner_twin import _convert, _seed

    covariance, coupling = scanner.noise_covariance, scanner.coil_coupling
    checked(scanner)
    seed, lines = _seed("noise_seed", kw.get("noise_seed")), kw.get("lines")
    if seed is not None and lines is not None:
        raise ValueError("the noise is that of a whole scan; add it after the lines")
    bare = replace(scanner, **dict.fromkeys(FIELDS))
    exact = replace(bare, digitiser=None)
    echo, band = scanner.echo, scanner.receive_band
    if echo is not None and any(echo.shift):
        exact = echoed(seq, maps, exact, echo.shift, kw)
    out = run(seq, maps, exact, *args, **{**kw, "noise_seed": None})
    samples, n = getattr(out, name), int(scanner.n_coils)
    clock: Any = None
    if echo is not None or band is not None or scanner.interference is not None:
        clock = _clock(seq, scanner, name)
    taken = clock if lines is None else clock and clock.only(lines)
    record: dict[str, Any] = {"noise_covariance": covariance, "coil_coupling": coupling}
    if echo is not None:
        phases = echo.phases(clock.repeat)
        samples = _turned(samples, taken.of_sample(phases[lines] if lines is not None else phases))
        record |= {"echo": echo, "echo_phase_rad": tuple(np.unique(phases).tolist())}
    if band is not None:
        samples = received(samples.flatten(1), band, taken, scanner.field_t).view(samples.shape)
        record["receive_band"] = band
    factor = np.eye(n) if covariance is None else covariance_factor(covariance)
    if seed is not None:
        noise = _noise_of(out, seed, kw.get("threads"))
        if band is not None:
            noise = coloured(noise.flatten(1), band, taken, scanner.field_t).view(samples.shape)
        samples = samples + _mixed(factor, noise)
    change: dict[str, Any] = {}
    if hasattr(out, "coil_maps") and exact.coil_maps is not bare.coil_maps:
        change["coil_maps"] = _bare_maps(bare, maps, out)
    if coupling is not None:
        factor = np.matmul(np.array(coupling), factor)
        samples = _mixed(coupling, samples)
        if hasattr(out, "coil_maps"):
            change["coil_maps"] = coupled(scanner, change.get("coil_maps", out.coil_maps))
    received_covariance = np.matmul(factor, factor.conj().T)
    record["received_covariance"] = tuple(map(tuple, received_covariance.tolist()))
    if scanner.interference is not None:
        # Every sample holds the noise of both components.
        rms = float(np.sqrt(2.0 * np.mean(np.square(out.noise_std))))
        extra, found = picked_up(scanner.interference, clock, rms, n, samples.device)
        if lines is not None:
            extra = extra[:, clock.samples_of(lines)]
        samples, record = samples + extra.view(samples.shape), record | found
    level = np.sqrt(np.diag(received_covariance).real)
    out = replace(out, **change, **{name: samples}, reception=record)
    return _convert(out, bare, coil_level=level)


def _turned(samples: Any, phase_rad: Any) -> Any:
    """``samples`` ``(coil, ...)`` turned by one phase for each sample of a coil."""
    import torch

    phase = torch.from_numpy(phase_rad).to(samples.device)
    turn = torch.polar(torch.ones_like(phase), phase).to(samples.dtype)
    return samples * turn.view(1, *samples.shape[1:])


def _clock(seq: Any, scanner: Any, name: str) -> Any:
    """The clock of ``seq``. ``scan`` of a uniform slice leaves the phases of the pulses and the receiver out."""
    errors = scanner.errors
    flat = errors is None or errors.slice_profile == "uniform"
    return read_clock(seq, scanner.field_t, without_phases=name == "kspace" and flat)


def _bare_maps(scanner: Any, maps: Any, out: Any) -> Any:
    """The coil maps of a ``Scan`` as ``scanner`` has them, without what ``echoed`` put on them."""
    from spectramr_io.scanner_closed_slice import _pixels_of

    matrix = tuple(out.coil_maps.shape[-2:])
    first = getattr(maps, "layers", [maps])[0]
    return _pixels_of(scanner, first, matrix, first.pd.shape[1] // matrix[1], None)


def _asked(scanner: Any) -> list[str]:
    return [n for n in FIELDS if getattr(scanner, n, None) is not None]


def refuse(scanner: Any) -> None:
    """Raises if ``scanner`` still has a field that the scan at hand would leave out."""
    if left := _asked(scanner):
        raise ValueError(f"{' and '.join(left)}: served by {SERVED}, not by this scan")
