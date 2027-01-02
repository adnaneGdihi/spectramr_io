"""MRI data I/O and loading for spectramr; the compiled core is :mod:`spectramr_io._native`.

Start with ``load(path)`` and ``save(path, array)`` (:mod:`spectramr_io.api`): one call per
file, the format taken from the suffix. For training there are plain torch datasets
(``VolumeDataset``, ``SliceDataset``) and torchio's API (``Subject``, ``Compose``, ``Queue``, ...;
:mod:`spectramr_io.subjects`); both load on first use.

Every attribute of the core is reachable here, including underscore names that ``import *``
skips, so ``spectramr_io.<name>`` is the one spelling callers use. The alias-preserving batch
transfer (``to_device``, ``pin_batch``, ``device_storages``) lives in :mod:`spectramr_io.transfer`,
the device prefetcher (``DevicePrefetcher``) in :mod:`spectramr_io.prefetch`, and the GPU's NUMA
placement (``gpu_local_cpus``, ``gpu_numa_node``) in :mod:`spectramr_io.numa`; all load on first
use, since they need torch.
Every mask the crate draws (families, timestep masks, the
line budget, repetition pairs, trajectories, SLE, Poisson) is served by :mod:`spectramr_io.masks`,
which loads on first use too. The Toeplitz normal operator of a 2-D trajectory on either device
(``toeplitz_kernel``, ``toeplitz_apply``) lives in :mod:`spectramr_io.toeplitz_entries`, the
3-D non-uniform FFT (``nufft3d_forward``, ``nufft3d_adjoint``) in :mod:`spectramr_io.nufft_3d`, and
top-k, k-th value and argsort with one tie rule on both devices (``topk``, ``kthvalue``,
``argsort``) in :mod:`spectramr_io.selection`.
The batched Hermitian eigendecomposition (``eigh``) and numpy's linear percentile of a tensor
(``percentile``) run on either device from :mod:`spectramr_io.hermitian` and
:mod:`spectramr_io.quantiles`.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io._native import *  # noqa: F403
from spectramr_io._stage_names import STAGES

_LAZY = {
    **dict.fromkeys(
        ("load", "save", "Volume", "detect_format", "FORMATS_READ", "FORMATS_WRITE"), "api"
    ),
    **dict.fromkeys(("device_storages", "pin_batch", "to_device"), "transfer"),
    "DevicePrefetcher": "prefetch",
    **dict.fromkeys(("VolumeDataset", "SliceDataset"), "torch_datasets"),
    # torchio's names (``spectramr_io.subjects``), so ``sio.`` stands where ``tio.`` did.
    **dict.fromkeys(
        (
            "Affine", "BiasField", "Blur", "Compose", "Crop", "CropOrPad", "Degrade",
            "ElasticDeformation", "Flip", "Gamma", "Ghosting", "GridAggregator", "GridSampler", "Image",
            "IntensityTransform", "LabelMap", "LabelSampler", "Lambda", "Noise", "OneOf", "Pad",
            "PatchSampler", "Queue", "RandomAffine", "RandomAnisotropy", "RandomBiasField",
            "RandomBlur", "RandomElasticDeformation", "RandomFlip", "RandomGamma",
            "RandomGhosting", "RandomNoise", "RandomSpike", "Resample", "RescaleIntensity",
            "Resize", "ScalarImage", "SpatialTransform", "Spike", "Subject", "SubjectsDataset",
            "SubjectsLoader", "Transform", "UniformSampler", "WeightedSampler", "ZNormalization",
            "degradations", "draw_scope", "seed",
        ),
        "subjects",
    ),
    "eigh": "hermitian",
    **dict.fromkeys(("espirit_maps", "ESPIRiTSubspace"), "csm_espirit"),
    "percentile": "quantiles",
    "NiftiProxy": "nifti_proxy",
    **dict.fromkeys(("string_dtype", "vlen_dtype"), "write"),
    **dict.fromkeys(("gpu_local_cpus", "gpu_numa_node"), "numa"),
    **dict.fromkeys(
        ("resample_area", "resample_grid", "resample_interpolate", "resample_grid_sample"),
        "resample_ops",
    ),
    **dict.fromkeys(("toeplitz_kernel", "toeplitz_apply"), "toeplitz_entries"),
    **dict.fromkeys(("nufft3d_forward", "nufft3d_adjoint"), "nufft_3d"),
    **dict.fromkeys(("topk", "kthvalue", "argsort"), "selection"),
    **{name: "subjects.mri" for names in STAGES.values() for name in names},
}
__all__ = [name for name in dir(_native) if not name.startswith("__")] + list(_LAZY)


def __getattr__(name: str) -> Any:
    if name == "__version__":
        # importlib.metadata costs about 60 ms to import, so it is read on first use only.
        from importlib.metadata import PackageNotFoundError, version

        try:
            globals()["__version__"] = version("spectramr-io")
        except PackageNotFoundError:
            # hasattr/getattr(..., default) catch AttributeError only.
            raise AttributeError("module 'spectramr_io' has no attribute '__version__'") from None
        return globals()["__version__"]
    if name in _LAZY or name == "masks":
        import importlib

        if name == "masks":
            return importlib.import_module("spectramr_io.masks")
        return getattr(importlib.import_module(f"spectramr_io.{_LAZY[name]}"), name)
    try:
        return getattr(_native, name)
    except AttributeError:
        raise AttributeError(f"module 'spectramr_io' has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | {"__version__"})
