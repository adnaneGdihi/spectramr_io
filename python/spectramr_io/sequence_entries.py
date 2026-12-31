"""The entries of the ``scanner_twin:play`` op of ``coverage.TENSOR_OPS``: the seven object maps
in, the samples and the played trajectory out. The state graph depends on the sequence only and is
built on the host for both devices. On CUDA its tables are uploaded, the maps are never read back,
and the device-to-host reads are the counts of occupied cells and of their tissues and the flag of
the maps' check."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io._kept import Kept, frozen
from spectramr_io.dispatch import resolved
from spectramr_io.play_memory import shares, threads_within

#: Device memory the amplitudes of layers summed ahead of the readouts may take; a layer more
#: than that costs a pass of its own.
_LAYER_BYTES = 6 << 30
#: The CUDA player sums the cells for every sample instead of by matrix products; the tests set it.
_DIRECT = False
#: What ``scanner_errors`` and ``scanner_volume`` add to a plan.
_EXTRA = (
    "gradient_delay_s",
    "eddy",
    "flip_scale",
    "poses",
    "pose_of_excitation",
    "merge_per_m",
    "layers",
    "spin_of",
    "spin_flips",
)
#: Everything a plan and its noise level depend on besides the sequence and the offset.
_PLANNED = (
    "matrix", "fov_mm", "slice_mm", "field_t", "concomitant", "min_amplitude", "snr0",
    "noise_crossover_t", "adc_known", "noise_std", *_EXTRA,
)  # fmt: skip
_PLANS = Kept(16)


@contextmanager
def _room_for(info: dict, cells: int, copies: int) -> Iterator[None]:
    """Names what a play asked for when the device has no room for its tables or its amplitudes,
    which are allocated before anything is launched."""
    import torch

    try:
        yield
    except torch.cuda.OutOfMemoryError as e:
        size = copies * 3 * 8 * info["held"] * cells / 2**30
        raise ValueError(
            f"play: {info['held']} states of {cells} cells need {size:.1f} GiB for their amplitudes, "
            "more than the device has free; raise min_amplitude, or play an object that turns less often"
        ) from e


def _plan(shape: Any, kw: dict) -> tuple[Any, dict, np.ndarray]:
    plan = _native.sequence_plan(
        kw["native_seq"], tuple(shape), kw["matrix"], kw["fov_mm"], kw["slice_mm"], kw["field_t"],
        kw["offset_mm"], kw["concomitant"], kw["min_amplitude"],
        **{name: kw[name] for name in _EXTRA if kw.get(name) is not None},
    )  # fmt: skip
    info = plan.info()
    if info["b_max"] > 100.0 and not kw["adc_known"]:
        raise ValueError(
            f"play: b = {info['b_max']:.0f} s/mm^2 needs an ADC map, and maps.adc_known is false"
        )
    return plan, info, noise_levels(info["dwell_s"], kw)


def noise_levels(dwell_s: Any, kw: dict) -> np.ndarray:
    """``scan``'s level for an acquisition of the full matrix, at each readout's dwell."""
    ny, nx = kw["matrix"]
    voxel = kw["fov_mm"][0] / ny * kw["fov_mm"][1] / nx * kw["slice_mm"]
    gain = _native.scanner_snr_gain(kw["field_t"], kw["noise_crossover_t"])
    count, level = ny * nx, kw["snr0"] * gain * voxel
    if kw.get("noise_std") is not None:
        level, count = kw["noise_std"]  # the voxel and matrix of a whole stack
    return 1.0 / (level * np.sqrt(count * np.asarray(dwell_s)))


def _prepared(shape: Any, device: Any, kw: dict) -> tuple[Any, dict, Any, dict]:
    """``(plan, info, noise std, device tables)``, kept between plays. Plays of one sequence that
    differ in their offset only, as the layers of a stack do, share one plan: the state graph does
    not depend on it, and only the offset of ``place`` changes."""
    import torch

    def make() -> tuple[Any, dict, Any, dict]:
        plan, info, std = _plan(shape, kw)
        tables = _native.gpu_sequence_tables(plan)
        with _room_for(info, shape[0] * shape[1], 2):
            tables = {k: torch.from_numpy(v).to(device) for k, v in tables.items()}
        return plan, info, std, tables

    key = (tuple(shape), str(device), *(frozen(kw.get(name)) for name in _PLANNED))
    plan, info, std, tables = _PLANS.of(kw["native_seq"], key, make)
    place = tables["place"].clone()
    place[6] = kw["offset_mm"] * 1e-3
    return plan, info, std, {**tables, "place": place}


def _diffusion(maps: Any, kw: dict) -> list[Any]:
    """The maps with an unknown ADC read as 0, as ``scan`` does."""
    maps = list(maps)
    if not kw["adc_known"]:
        maps[3] = maps[3].new_zeros(maps[3].shape)
    return maps


def _result(samples: Any, info: dict, std: np.ndarray) -> dict:
    keys = ("k", "t_s", "samples", "states", "dropped")
    out = {"signal": samples, "noise_std": std, **{key: info[key] for key in keys}}
    if "k_nominal" in info:
        out["k"], out["k_played"] = info["k_nominal"], info["k"]
    if "merged" in info:
        out["merged"] = info["merged"]
    # The plan is kept, so its arrays are not handed out.
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in out.items()}


def _stacked(out: Any, kw: dict) -> Any:
    """``out`` as its layer's share, added to the layers before it."""
    if kw.get("weight", 1.0) != 1.0:
        out *= kw["weight"]
    if kw.get("previous") is not None:
        out += kw["previous"]
    return out


def play_cpu(*maps: Any, coils: Any, t2_prime: Any, spread: Any = None, **kw: Any) -> dict:
    import torch

    maps = _diffusion(maps, kw)
    arrays = [resolved(t.detach().contiguous()).numpy() for t in maps]
    plan, info, std = _plan(arrays[0].shape, kw)
    n_coils = coils.shape[0] // max(1, len(kw.get("poses") or ()))
    out = np.empty((n_coils, len(info["t_s"])), dtype=np.complex64)
    if t2_prime is not None:
        t2_prime = resolved(t2_prime.detach().contiguous()).numpy()
    coils = resolved(coils.detach().contiguous()).numpy()
    warp = kw.get("warp")
    if warp is not None:
        warp = warp.numpy()
    if spread is not None:
        spread = resolved(spread.detach().contiguous()).numpy()
    spins = kw.get("spins")
    threads = threads_within(info["held"], *arrays[0].shape[::-1], out.size, kw["threads"])
    plan.play_cpu(arrays, t2_prime, coils, out, std.tolist(), None, threads, warp,
                  kw.get("readouts"), spread, None if spins is None else spins.numpy())  # fmt: skip
    total = _stacked(torch.from_numpy(out), kw)
    if kw["noise_seed"] is not None:
        _native.sequence_noise(plan, total.numpy(), std.tolist(), kw["noise_seed"], kw["threads"])
    return _result(total, info, std)


def _alike(maps: list[Any], at: Any) -> tuple[Any, Any] | None:
    """One cell for each set of equal T1, T2, ADC and B1 among the cells ``at``, and the set of
    every one of them; None where that does not halve the cells to follow."""
    import torch

    if not len(at):
        return None
    rows = torch.stack([maps[i].flatten()[at].view(torch.int32) for i in (0, 1, 3, 6)], 1)
    rows, of, size = torch.unique(rows, dim=0, return_inverse=True, return_counts=True)
    if 2 * len(rows) > len(at):
        return None
    first = torch.argsort(of, stable=True)[size.cumsum(0) - size]
    return at[first], of.to(torch.int32)


def play_cuda(
    *maps: Any, frame: tuple[int, int], coils: Any, t2_prime: Any, spread: Any = None, **kw: Any
) -> dict:
    import torch

    from spectramr_io import gpu

    gpu.init()
    maps = [resolved(t.detach().contiguous()) for t in _diffusion(maps, kw)]
    device, cells = maps[0].device, maps[0].numel()
    plan, info, std, tables = _prepared(maps[0].shape, device, kw)
    coils = resolved(coils.detach().contiguous())
    if t2_prime is not None:
        t2_prime = resolved(t2_prime.detach().contiguous())
    # The amplitudes are kept for the occupied cells only.
    at = torch.nonzero(maps[2].flatten() > 0).flatten().to(torch.int32)
    # Cells of one tissue have the same amplitudes unless their place enters: they are followed once.
    placed = kw.get("poses") or kw.get("warp") is not None or kw["concomitant"]
    placed = placed or kw.get("spins") is not None
    same = None if placed else _alike(maps, at)
    layers = len(kw.get("layers") or ())
    capacity = 1
    if layers and info["combinable"]:
        capacity = max(1, min(layers, _LAYER_BYTES // (8 * 3 * cells * info["held"]) - 1))
    n_coils = coils.shape[0] // max(1, len(kw.get("poses") or ()))
    amps = 3 * info["held"]

    def allocate(cells: int, space: int) -> tuple[Any, Any, Any, Any]:
        many: Any = {"dtype": torch.complex64, "device": device}
        return (
            torch.zeros(capacity * amps * cells, **many),
            torch.zeros(amps * cells, **many),
            torch.empty(4 * (capacity + 1) * cells, dtype=torch.float32, device=device),
            torch.empty(space, dtype=torch.uint8, device=device),
        )

    parts, (amp, scratch, coef, work) = shares(
        at, same, info["held"], capacity,
        lambda n: _native.gpu_sequence_work(plan, n_coils, n, _DIRECT), allocate,
    )  # fmt: skip
    cycles = torch.zeros(cells, dtype=torch.float64, device=device)
    status = torch.zeros(1, dtype=torch.int32, device=device)
    size = (n_coils, len(info["t_s"]))
    out = torch.zeros(size, dtype=torch.complex64, device=device)
    if spread is not None:
        spread = resolved(spread.detach().contiguous())
    for some, tissue in parts:
        n = len(some if tissue is None else tissue[0])
        _native.gpu_sequence_play(
            plan,
            *frame,
            maps,
            t2_prime,
            coils,
            tables,
            some,
            amp[: capacity * amps * n],
            scratch[: amps * n],
            cycles,
            coef[: 4 * (capacity + 1) * n],
            work,
            status,
            out,
            tissue,
            capacity,
            kw.get("warp"),
            kw.get("readouts"),
            spread,
            _DIRECT,
            kw.get("spins"),
        )
    if flags := int(status.item()):
        what = (
            "a non-finite value or a negative pd" if flags & 1
            else "pd > 0 but t1_ms or t2_ms <= 0" if flags & 2
            else "a t2_prime_ms that is not positive"
        )  # fmt: skip
        raise ValueError(f"play: a cell holds {what}")
    out = _stacked(out, kw)
    if kw["noise_seed"] is not None:
        per = np.repeat(std, info["samples"]).astype(np.float32)
        level = torch.from_numpy(per).to(device)
        _native.gpu_sequence_noise(*frame, kw["noise_seed"], level, out)
    return _result(out, info, std)


def noise_cpu(samples: Any, std: Any, *, seed: int, threads: int | None = None) -> Any:
    """``samples`` ``(coil, sample)`` plus the engine's noise draws of ``seed``, in place."""
    out = samples.numpy()
    _native.sequence_sample_noise(out, std.numpy(), seed, threads)
    return samples


def noise_cuda(
    samples: Any, std: Any, *, seed: int, frame: tuple[int, int], threads: None = None
) -> Any:
    """:func:`noise_cpu` on the device; the dispatch refuses ``threads``."""
    from spectramr_io import gpu

    gpu.init()
    _native.gpu_sequence_noise(*frame, seed, std, samples)
    return samples
