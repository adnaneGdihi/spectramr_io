"""Which backend runs each tensor op: the op table ``dispatch.op`` reads and the CUDA ratchet.

Ruling 2026-12-11: every op has a CPU path and a CUDA path. ``TENSOR_OPS`` maps an op name
(``family`` for the existing ones, ``family:op`` for new ones) to the entry of each backend: a
``_native`` function name, or a callable of ``op_entries``. Every row has a ``cpu`` and a ``cuda``
entry; ``violations`` names the rows that do not.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr_io import (
    area_entries,
    balanced_history,
    coil_entries,
    coil_ops,
    coil_reduce_ops,
    filter_entries,
    flow_trace,
    hermitian,
    norm_entries,
    nufft_3d,
    op_entries,
    patient_entries,
    quantiles,
    resample_ops,
    saturation_entries,
    scanner_entries,
    selection,
    sequence_entries,
    toeplitz_entries,
    transform_entries,
    window_entries,
)
from spectramr_io.cleanup.deface import DEFACE, deface_run
from spectramr_io.cleanup.gibbs import UNRING, unring_run
from spectramr_io.cleanup.n4 import N4, n4_run
from spectramr_io.cleanup.susceptibility import (
    SUSCEPTIBILITY,
    UNWARP,
    susceptibility_run,
    unwarp_run,
)
from spectramr_io.diffusion.csd import CSD, RESPONSE, csd_run, response_run
from spectramr_io.diffusion.kurtosis import KURTOSIS, kurtosis_run
from spectramr_io.diffusion.noddi import NODDI, noddi_run
from spectramr_io.diffusion.peaks import PEAKS, peaks_run
from spectramr_io.diffusion.tracking import TRACK, TRACK_FOD, track_fod_run, track_run
from spectramr_io.solvers import SOLVE, STEPS
from spectramr_io.solvers import entries as solver_entries
from spectramr_io.solvers import stepped as step_entries
from spectramr_io.spatial.brain import BRAIN, brain_run
from spectramr_io.spatial.deformable import DEFORM, deform_run
from spectramr_io.spatial.mask_tools import MASK, mask_run
from spectramr_io.spatial.register import REGISTER, register_run

TENSOR_OPS: dict[str, dict[str, Any]] = {
    "reorient": {"cpu": op_entries.reorient_cpu, "cuda": op_entries.reorient_cuda},
    "noise_fit": {"cpu": op_entries.noise_fit_cpu, "cuda": op_entries.noise_fit_cuda},
    "nex_average": {"cpu": op_entries.nex_cpu, "cuda": op_entries.nex_cuda},
    # The coil noise fit is the ``noise_fit`` row above (one owner); there is no ``coils:noise_fit``.
    "coils:power_iter": {"cpu": coil_entries.power_iter_cpu, "cuda": coil_entries.power_iter_cuda},
    "coils:calibrated_maps": {
        "cpu": coil_entries.calibrated_cpu,
        "cuda": coil_entries.calibrated_cuda,
    },
    "coils:espirit": {"cpu": coil_entries.espirit_cpu, "cuda": coil_entries.espirit_cuda},
    coil_ops.UNIT_RSS: {"cpu": coil_ops.unit_rss_cpu, "cuda": coil_ops.unit_rss_cuda},
    coil_ops.MIX: {"cpu": coil_ops.mix_cpu, "cuda": coil_ops.mix_cuda},
    coil_ops.SENSE: {"cpu": coil_ops.sense_cpu, "cuda": coil_ops.sense_cuda},
    coil_reduce_ops.RSS: {"cpu": coil_reduce_ops.rss_cpu, "cuda": coil_reduce_ops.rss_cuda},
    coil_reduce_ops.MAGNITUDE: {
        "cpu": coil_reduce_ops.magnitude_cpu,
        "cuda": coil_reduce_ops.magnitude_cuda,
    },
    # CUDA: torch's product, and the host-built keep set copied to the device (host inputs).
    coil_reduce_ops.MASK_COV: {
        "cpu": coil_reduce_ops.mask_covariance_cpu,
        "cuda": coil_reduce_ops.mask_covariance_cuda,
    },
    coil_reduce_ops.SUBSET_KEEP: {
        "cpu": coil_reduce_ops.subset_keep_cpu,
        "cuda": coil_reduce_ops.subset_keep_cuda,
    },
    "window:extract": {"cpu": window_entries.extract_cpu, "cuda": window_entries.extract_cuda},
    "window:weight": {"cpu": window_entries.weight_cpu, "cuda": window_entries.weight_cuda},
    "window:accumulate": {
        "cpu": window_entries.accumulate_cpu,
        "cuda": window_entries.accumulate_cuda,
    },
    "window:finish": {"cpu": window_entries.finish_cpu, "cuda": window_entries.finish_cuda},
    "resample:area": {"cpu": area_entries.area_cpu, "cuda": area_entries.area_cuda},
    "resample:grid": {"cpu": "resample_grid", "cuda": resample_ops.resample_grid_cuda},
    "resample:interpolate": {
        "cpu": "resample_interpolate",
        "cuda": resample_ops.resample_interpolate_torch,
    },
    "resample:grid_sample": {
        "cpu": "resample_grid_sample",
        "cuda": resample_ops.resample_grid_sample_torch,
    },
    # Selection: CPU is the native kernel, CUDA torch's segmented sort with the same tie rule
    # (``selection``'s docstring); ``stable=False`` on CUDA leaves ties to torch.
    selection.TOPK: {"cpu": selection.topk_cpu, "cuda": selection.topk_cuda},
    selection.KTH: {"cpu": selection.kth_cpu, "cuda": selection.kth_cuda},
    selection.ARGSORT: {"cpu": selection.argsort_cpu, "cuda": selection.argsort_cuda},
    toeplitz_entries.KERNEL: {
        "cpu": toeplitz_entries.kernel_cpu,
        "cuda": toeplitz_entries.kernel_cuda,
    },
    toeplitz_entries.APPLY: {
        "cpu": toeplitz_entries.apply_cpu,
        "cuda": toeplitz_entries.apply_cuda,
    },
    # Both devices: torch's FFT, gather and scatter.
    nufft_3d.FORWARD: {"cpu": nufft_3d.forward_entry, "cuda": nufft_3d.forward_entry},
    nufft_3d.ADJOINT: {"cpu": nufft_3d.adjoint_entry, "cuda": nufft_3d.adjoint_entry},
    **{
        f"transform:{name}": {
            "cpu": getattr(mod, f"{name}_cpu"),
            "cuda": getattr(mod, f"{name}_cuda"),
        }
        for mod, names in (
            (transform_entries, ("flip", "crop", "pad")),
            (
                filter_entries,
                ("gaussian_filter", "correlate1d", "unary", "shift_kspace", "fourier_shift"),
            ),
        )
        for name in names
    },
    **{
        f"norm:{name}": {
            "cpu": getattr(norm_entries, f"{name}_cpu"),
            "cuda": getattr(norm_entries, f"{name}_cuda"),
        }
        for name in ("zscore", "minmax", "percentile", "kspace_normalize", "kspace_denormalize")
    },
    # CPU the native Householder/QL eigh (float64), CUDA the native batched Jacobi (n <= 32) and,
    # above that, Householder/QL with one block per matrix.
    hermitian.EIGH: {"cpu": hermitian.eigh_cpu, "cuda": hermitian.eigh_cuda},
    # numpy's linear percentile: CPU the native select, CUDA a torch sort on the same plan.
    quantiles.PERCENTILE: {"cpu": quantiles.percentile_cpu, "cuda": quantiles.percentile_cuda},
    # Every named reconstruction: one generic algorithm on either backend, held per method in
    # ``precision_table.rs`` as ``solver:<name>``.
    SOLVE: {"cpu": solver_entries.solve_cpu, "cuda": solver_entries.solve_cuda},
    STEPS: {"cpu": step_entries.steps_cpu, "cuda": step_entries.steps_cuda},
    # The virtual patient (``spectramr_io.patient_twin``) and its tumour.
    "patient_twin:grow": {"cpu": patient_entries.grow_cpu, "cuda": patient_entries.grow_cuda},
    "patient_twin:render": {
        "cpu": patient_entries.render_cpu,
        "cuda": patient_entries.render_cuda,
    },
    # The simulated scan (``spectramr_io.scanner_twin``): kernels/scanner_twin and its NVRTC twin.
    "scanner_twin:noise": {"cpu": sequence_entries.noise_cpu, "cuda": sequence_entries.noise_cuda},
    "scanner_twin:play": {
        "cpu": sequence_entries.play_cpu,
        "cuda": sequence_entries.play_cuda,
    },
    # Blood that moves through the slice of a cine (``spectramr_io.cine_inflow``): kernels/parcels.
    balanced_history.FOLLOW: {
        "cpu": balanced_history.follow_cpu,
        "cuda": balanced_history.follow_cuda,
    },
    # Blood through the flow of a net of vessels (``spectramr_io.vessel_volume``): kernels/streamline.
    flow_trace.FOLLOW: {"cpu": flow_trace.follow_cpu, "cuda": flow_trace.follow_cuda},
    "scanner_twin:scan": {"cpu": scanner_entries.scan_cpu, "cuda": scanner_entries.scan_cuda},
    # Magnetisation transfer and CEST (``spectramr_io.saturation_scan``): kernels/saturation.
    "saturation:prepare": {
        "cpu": saturation_entries.prepare_cpu,
        "cuda": saturation_entries.prepare_cuda,
    },
    # Spatial preparation (``spectramr_io.spatial``): one torch implementation on either device.
    REGISTER: {"cpu": register_run, "cuda": register_run},
    DEFORM: {"cpu": deform_run, "cuda": deform_run},
    MASK: {"cpu": mask_run, "cuda": mask_run},
    BRAIN: {"cpu": brain_run, "cuda": brain_run},
    # Image clean-up (``spectramr_io.cleanup``): likewise.
    DEFACE: {"cpu": deface_run, "cuda": deface_run},
    N4: {"cpu": n4_run, "cuda": n4_run},
    UNRING: {"cpu": unring_run, "cuda": unring_run},
    SUSCEPTIBILITY: {"cpu": susceptibility_run, "cuda": susceptibility_run},
    UNWARP: {"cpu": unwarp_run, "cuda": unwarp_run},
    # Diffusion beyond the tensor (``spectramr_io.diffusion``), likewise.
    KURTOSIS: {"cpu": kurtosis_run, "cuda": kurtosis_run},
    RESPONSE: {"cpu": response_run, "cuda": response_run},
    CSD: {"cpu": csd_run, "cuda": csd_run},
    PEAKS: {"cpu": peaks_run, "cuda": peaks_run},
    NODDI: {"cpu": noddi_run, "cuda": noddi_run},
    TRACK: {"cpu": track_run, "cuda": track_run},
    TRACK_FOD: {"cpu": track_fod_run, "cuda": track_fod_run},
}
#: The ``transform:*`` / ``norm:*`` CUDA entries run torch's kernels on the caller's stream (``flip``
#: the NVRTC reorient gather); each entry's docstring states its bound against the host.
#: Ops whose CUDA entry reads ``threads`` (the noise fit's host calibration step); every other
#: CUDA entry refuses a non-None ``threads`` in ``dispatch.op``.
CUDA_THREADS: frozenset[str] = frozenset({"noise_fit"})


def violations(ops: Mapping[str, Mapping[str, Any]] = TENSOR_OPS) -> list[str]:
    """The rows of ``ops`` that lack a ``cpu`` or a ``cuda`` entry."""
    return [f"{o}: no {b} entry" for o, p in ops.items() for b in ("cpu", "cuda") if b not in p]
