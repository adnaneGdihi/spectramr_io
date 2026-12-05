"""Write the k-space goldens for ``test_degrade_kspace.py`` from the Python owners, one per family.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_degrade_kspace_golden.py``.
The k-space families (coils, lines and sampling, motion and phase) through the loader's binder,
as ``gen_degrade_signal_golden.py`` does, on four coils so coil axes have coils to drop. A case
key is ``source__axis__variant__kind__theta``; ``opts__axis__variant`` holds the variant's
axis kwargs as JSON.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from gen_degrade_signal_golden import GEOM, MASTER, THETAS, inputs, recorded
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations.catalogue import (
    flow_vessels,
    hardware_gradient,
    receive_adc,
    receive_common,
    receive_noise,
)
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.slice2d import blur, fields, sampling_vd_radial
from spectramr.infrastructure.physics.digital_twin import fields as twin_fields
from spectramr.infrastructure.physics.digital_twin import kspace_phase, rf_interference
from spectramr.infrastructure.physics.digital_twin import motion as twin_motion

HERE = Path(__file__).parent
SHAPE = (2, 4, 8, 6)
#: (source, axis, variant, kwargs, where its draws are made, the attribute, draw names, kinds);
#: ``module`` may be a list of ``(module, attribute)`` pairs recorded into one log, in call order.
LINES = (
    ("physics_registry", "coil_dropout", "full", {"mode": "full"}, receive_adc,
     "per_sample_rand", ("rand",), ("complex", "real", "nonfinite", "nonfinite_real")),
    ("physics_registry", "coil_dropout", "partial", {"mode": "partial"}, receive_adc,
     "per_sample_rand", ("rand",), ("complex", "real")),
    ("physics_registry", "nyquist_ghost", "default", {}, None, None, (), ("complex", "real", "nonfinite", "nonfinite_real")),
    ("physics_registry", "partial_fourier", "default", {}, None, None, (), ("complex", "real", "nonfinite", "nonfinite_real")),
    ("physics_registry", "cartesian_undersamp", "default", {}, torch, "randperm", ("perm",),
     ("complex", "real", "nonfinite", "nonfinite_real")),
    ("physics_registry", "spike", "default", {}, rf_interference, "per_sample_rand", ("rand",),
     ("complex", "real", "nonfinite", "nonfinite_real")),
    ("physics_registry", "spike", "p03", {"probability": 0.3}, rf_interference,
     "per_sample_rand", ("rand",), ("complex", "real")),
)  # fmt: skip
ALL = ("complex", "real", "nonfinite", "nonfinite_real")
PAIR = ("re", "im")
WINDOWS = (
    ("physics_registry", "gibbs", "default", {}, None, None, (), ALL),
    ("physics_registry", "gibbs", "override", {"truncation_fraction": 0.5}, None, None, (),
     ("complex", "real")),
    ("physics_registry", "recon_apodization", "default", {}, None, None, (), ALL),
    ("physics_registry", "recon_apodization", "fermi", {"window": "fermi", "max_strength": 0.8},
     None, None, (), ("complex", "real")),
    ("physics_registry", "recon_apodization", "hann", {"window": "hann"}, None, None, (),
     ("complex",)),
    ("physics_registry", "zero_fill_interp", "default", {}, None, None, (), ALL),
    ("physics_registry", "t2star_blur", "default", {}, None, None, (), ALL),
    ("physics_registry", "t2star_blur", "gradient", {"echo": "gradient"}, None, None, (),
     ("complex", "real")),
    ("physics_registry", "resolution_snr", "default", {}, blur, "per_sample_normal_pair", PAIR,
     ("complex", "real")),
    ("physics_registry", "antialias_rolloff", "default", {}, None, None, (), ALL),
    ("physics_registry", "antialias_rolloff", "noise", {"noise_sigma": 0.1}, receive_common,
     "per_sample_normal_pair", PAIR, ("complex", "real")),
)  # fmt: skip
SAMPLING = (
    ("physics_registry", "vd_cartesian", "default", {}, torch, "multinomial", ("lines",), ALL),
    ("physics_registry", "vd_cartesian", "a1", {"alpha": 1.0, "R_max": 4.0}, torch,
     "multinomial", ("lines",), ("complex", "real")),
    ("core_library", "kspace_undersample", "default", {}, torch, "randperm", ("perm",), ALL),
    ("physics_registry", "vd_undersamp", "default", {}, torch, "rand", ("rand",), ALL),
)  # fmt: skip
BLUR = (("core_library", "gaussian_blur", "default", {}, None, None, (), ALL),)
MOTION = (
    ("physics_registry", "translation_drift", "default", {}, None, None, (), ALL),
    ("physics_registry", "sudden_motion", "default", {}, None, None, (), ("complex", "real")),
    ("physics_registry", "random_motion", "default", {}, torch, "rand", ("rand",),
     ("complex", "real")),
    ("core_library", "motion", "default", {}, torch, ("randperm", "rand"), ("perm", "rand"),
     ("complex", "real")),
    ("physics_registry", "mechanical_vibration", "default", {}, hardware_gradient,
     "per_sample_rand", ("rand",), ("complex", "real")),
    ("physics_registry", "mechanical_vibration", "fast", {"frequency_hz": 37.0, "tr_s": 0.007},
     hardware_gradient, "per_sample_rand", ("rand",), ("complex",)),
)  # fmt: skip
PHASE = (
    ("physics_registry", "stimulated_echo", "default", {}, torch, "rand", ("rand",),
     ("complex", "real")),
    ("physics_registry", "iq_ghost", "default", {}, torch, "rand", ("rand",), ALL),
    ("physics_registry", "concomitant_phase", "default", {}, None, None, (), ALL),
    ("physics_registry", "concomitant_phase", "strong", {"b0_T": 0.05, "voxel_size_mm": 8.0},
     None, None, (), ("complex",)),
    ("physics_registry", "eddy", "default", {}, kspace_phase, "per_sample_randn", ("randn",),
     ("complex", "real")),
    ("physics_registry", "gradient_delay", "default", {}, None, None, (), ALL),
)  # fmt: skip
BURST = [(receive_noise, "per_sample_rand"), (receive_common, "per_sample_normal_pair")]
RECEIVE = (
    ("physics_registry", "emi_burst", "default", {}, BURST, None, ("start", "re", "im"), ALL),
    ("physics_registry", "emi_burst", "wide", {"frac_max": 0.6, "sigma_max": 1.0}, BURST, None,
     ("start", "re", "im"), ("complex", "real")),
    ("physics_registry", "correlated_coil_noise", "default", {}, receive_common,
     "per_sample_normal_pair", PAIR, ("complex", "real")),
    ("physics_registry", "correlated_coil_noise", "s1", {"sigma_max": 1.0, "n_coils": 4},
     receive_common, "per_sample_normal_pair", PAIR, ("complex",)),
)  # fmt: skip
FOLD = (
    ("physics_registry", "fov_foldover", "default", {}, None, None, (), ALL),
    ("physics_registry", "fov_foldover", "r8", {"max_reduction": 0.8}, None, None, (),
     ("complex", "real")),
)  # fmt: skip
#: Last draw names that collect every later recorded call (one per sample).
MERGED = {"rows"}
EMI = (
    ("physics_registry", "emi", "default", {}, torch, "rand", ("pos", "amp", "rows"), ALL),
    ("physics_registry", "emi", "two", {"n_tones": 2, "max_amp_ratio": 0.6}, torch, "rand",
     ("pos", "amp", "rows"), ("complex", "real")),
)  # fmt: skip
FIELDS = (
    ("physics_registry", "coil_miscal", "default", {}, fields, "per_sample_rand", ("rand",), ALL),
)  # fmt: skip
#: file: (ops, input shape); the blur radius at θ = 1 (13 px) needs planes above 13 px.
#: Draw-based parity at a larger plane than the family files (non-square, even and odd halves).
LARGE = (
    ("physics_registry", "resolution_snr", "default", {}, blur, "per_sample_normal_pair", PAIR,
     ("complex",)),
    ("physics_registry", "vd_undersamp", "default", {}, torch, "rand", ("rand",), ("complex",)),
    ("physics_registry", "emi", "default", {}, torch, "rand", ("pos", "amp", "rows"),
     ("complex",)),
)  # fmt: skip
WARP = (
    ("physics_registry", "rigid_motion", "default", {}, twin_motion, "per_sample_rand", ("rand",),
     ALL),
    ("physics_registry", "rigid_motion", "trans", {"max_rotation": 0.0}, twin_motion,
     "per_sample_rand", ("rand",), ("complex", "real")),
    ("physics_registry", "rigid_motion", "ovr", {"max_translation": 2.0}, twin_motion,
     "per_sample_rand", ("rand",), ("complex",)),
    ("physics_registry", "pulsatile_motion", "default", {}, torch, "rand", ("rand",), ALL),
    ("physics_registry", "pulsatile_motion", "bins4", {"n_phase_bins": 4, "max_amplitude_px": 3.0},
     torch, "rand", ("rand",), ("complex", "real")),
)  # fmt: skip
RADIAL = (
    ("physics_registry", "radial_undersamp", "default", {}, torch, "rand", ("rand",), ALL),
    ("physics_registry", "radial_undersamp", "r4", {"R_max": 4.0}, torch, "rand", ("rand",),
     ("complex", "real")),
)  # fmt: skip
FLOW = (
    ("physics_registry", "flow_ghosts", "default", {}, flow_vessels, "per_sample_rand", ("rand",),
     ALL),
    ("physics_registry", "flow_ghosts", "fast", {"tr_ms": 7.0, "t_card_ms": 800.0}, flow_vessels,
     "per_sample_rand", ("rand",), ("complex", "real")),
)  # fmt: skip
FIELDMAPS = (
    ("physics_registry", "b0", "default", {}, twin_fields, "per_sample_randn", ("randn",), ALL),
    ("physics_registry", "b0", "s", {"strength": 0.4}, twin_fields, "per_sample_randn", ("randn",),
     ("complex", "real")),
)  # fmt: skip
#: Cached owner helpers cleared before each case, so every case makes (and records) its draws.
CLEAR = (sampling_vd_radial._radial_spoke_cover,)
FILES = {
    "degrade_kspace_golden.npz": (LINES, SHAPE),
    "degrade_windows_golden.npz": (WINDOWS, SHAPE),
    "degrade_sampling_golden.npz": (SAMPLING, SHAPE),
    "degrade_blur_golden.npz": (BLUR, (1, 2, 16, 14)),
    "degrade_motion_golden.npz": (MOTION, SHAPE),
    "degrade_phase_golden.npz": (PHASE, SHAPE),
    "degrade_fields_golden.npz": (FIELDS, SHAPE),
    "degrade_emi_golden.npz": (EMI, SHAPE),
    "degrade_receive_golden.npz": (RECEIVE, SHAPE),
    "degrade_fold_golden.npz": (FOLD, (2, 3, 16, 6)),
    "degrade_large_golden.npz": (LARGE, (1, 2, 40, 33)),
    "degrade_warp_golden.npz": (WARP, (2, 3, 12, 10)),
    "degrade_radial_golden.npz": (RADIAL, (2, 2, 14, 11)),
    "degrade_flow_golden.npz": (FLOW, (3, 2, 20, 16)),
    "degrade_fieldmaps_golden.npz": (FIELDMAPS, (2, 2, 12, 9)),
}


def write(file: str, ops, shape, given=None, voxel=None) -> None:
    """``given``: ``(axis, variant) -> {input name: array}``, recorded as ``input__`` keys;
    ``voxel``: ``(axis, variant) -> voxel_mm``, every case of ``voxel``'s axes recorded."""
    xs = inputs(shape)
    arrays: dict[str, np.ndarray] = {
        "meta__torch": np.array(torch.__version__),
        "meta__master": np.array(MASTER),
    }
    arrays.update({f"x__{k}": v.numpy() for k, v in xs.items()})
    for source, axis, variant, kwargs, module, attr, names, kinds in ops:
        arrays[f"opts__{axis}__{variant}"] = np.array(json.dumps(kwargs))
        extra = (given or {}).get((axis, variant), {})
        arrays.update({f"input__{axis}__{variant}__{k}": v for k, v in extra.items()})
        bound = SOURCES[source].bind(axis, dict(kwargs), {})
        geom = GEOM
        if voxel is not None and axis in {a for a, _ in voxel}:
            vox = voxel.get((axis, variant))
            arrays[f"voxel__{axis}__{variant}"] = np.array(json.dumps(vox))
            geom = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=vox)
        for kind in kinds:
            for theta in THETAS:
                log: list[torch.Tensor] = []
                for fn in CLEAR:
                    fn.cache_clear()
                pairs = module if isinstance(module, list) else [(module, attr)]
                with ExitStack() as stack, torch.no_grad():
                    for m, a in pairs:
                        stack.enter_context(recorded(m, a, log))
                    kw = {k: torch.from_numpy(v) for k, v in extra.items()}
                    out = bound.run(xs[kind].clone(), theta, MASTER, geometry=geom, inputs=kw)
                case = f"{source}__{axis}__{variant}__{kind}__{theta}"
                arrays[f"out__{case}"] = out.numpy()
                if len(log) > len(names) and not (names and names[-1] in MERGED):
                    raise RuntimeError(f"{case}: {len(log)} draws recorded, expected {names}")
                if len(log) > len(names):  # per_sample_rand's one torch.rand per sample
                    k = len(names) - 1
                    log = [*log[:k], torch.cat([t.reshape(-1) for t in log[k:]])]
                for name, t in zip(names, log, strict=False):
                    arrays[f"draw__{case}__{name}"] = t.reshape(-1).to(torch.float32).numpy()
    path = HERE / file
    np.savez_compressed(path, **arrays)
    print(path, path.stat().st_size, "bytes", len(arrays), "arrays")


if __name__ == "__main__":
    for file, (ops, shape) in FILES.items():
        write(file, ops, shape)
