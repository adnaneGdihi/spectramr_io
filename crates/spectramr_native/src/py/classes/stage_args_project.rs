//! The project transforms' stages (`transforms::project`), by class name or registry name; their
//! construction-time checks are `stage_args_project_check`. Peak memory: the stage arguments.

use super::super::super::coils::compress::Solver;
use super::super::super::kernels::linalg::C64;
use super::super::super::transforms::project::acquired::AcquiredMeasurement;
use super::super::super::transforms::project::bookkeeping::{
    EnsureSpatialConsistency, KSpaceToInput, NoOp, RefuseSpatialAugmentationOfPaddedSlice,
    StampAcquiredExtent, SyncSubjectAttributes,
};
use super::super::super::transforms::project::coils::{CoilKeep, Rule};
use super::super::super::transforms::project::combine::{CoilCombine, Method, RealInput};
use super::super::super::transforms::project::compress::SvdCompression;
use super::super::super::transforms::project::espirit_stage::EspiritSensitivity;
use super::super::super::transforms::project::kept::KeptMeasurementCheck;
use super::super::super::transforms::project::kspace_norm::KSpaceNormalization;
use super::super::super::transforms::project::kspace_scale::{Domain, PatchDims, ScaleSpec};
use super::super::super::transforms::project::noise_gate::NoiseGate;
use super::super::super::transforms::project::normalize::{
    ImageNormalization, Magnitude, Strategy, ZeroStd,
};
use super::super::super::transforms::project::physics_mask::PhysicsMasking;
use super::super::super::transforms::project::scout::ScoutAcquisition;
use super::super::super::transforms::project::sync::PhysicsSynchronization;
use super::super::super::transforms::project::truncation::KSpaceTruncation;
use super::super::super::transforms::project::undersample::ImageUndersampling;
use super::super::super::transforms::project::whiten::CoilWhitening;
use super::super::super::transforms::stage::Stage;
use super::espirit_py::EspiritCacheCore;
use super::loader_mask_py::LoaderMaskCore;
use super::stages::{Plan, over};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    Ok(match kind {
        "StampAcquiredExtent" => Box::new(StampAcquiredExtent),
        "RefuseSpatialAugmentationOfPaddedSlice" => {
            Box::new(RefuseSpatialAugmentationOfPaddedSlice)
        }
        "_NoOpTransform" => Box::new(NoOp),
        "_SyncSubjectAttributes" => Box::new(SyncSubjectAttributes),
        "_KSpaceToInputTransform" => Box::new(KSpaceToInput),
        "EnsureSpatialConsistency" => {
            let np = op.py().import("numpy")?;
            let a = np
                .call_method1(
                    "asarray",
                    (op.getattr("reference_affine")?, np.getattr("float64")?),
                )?
                .call_method0("tolist")?;
            let rows: Vec<[f64; 4]> = a.extract()?;
            let affine: [[f64; 4]; 4] = rows.try_into().map_err(|_| {
                PyValueError::new_err("EnsureSpatialConsistency reference_affine must be 4x4")
            })?;
            Box::new(EnsureSpatialConsistency { affine })
        }
        "CoilSubset" | "coil_subset" | "CoilDropout" | "coil_dropout" => {
            let rule = if matches!(kind, "CoilSubset" | "coil_subset") {
                Rule::Subset(op.getattr("kept_coils")?.extract()?)
            } else {
                Rule::Dropout {
                    probability: op.getattr("drop_probability")?.extract()?,
                    min_coils: op.getattr("min_coils")?.extract()?,
                }
            };
            let full_reference = matches!(rule, Rule::Subset(_))
                && op.getattr("reference")?.extract::<String>()? == "full";
            let given = over(o, "keep")?
                .map(|k| k.call_method0("tolist")?.extract::<Vec<bool>>())
                .transpose()?;
            Box::new(CoilKeep {
                rule,
                full_reference,
                non_coil: op.getattr("_non_coil_keys")?.extract()?,
                given,
            })
        }
        "CoilWhitening" | "coil_whitening" => {
            let cov = op.getattr("_committed_cov")?;
            let committed = if cov.is_none() {
                None
            } else {
                let torch = op.py().import("torch")?;
                let pairs: Vec<f64> = torch
                    .call_method1("view_as_real", (cov,))?
                    .call_method0("flatten")?
                    .call_method0("tolist")?
                    .extract()?;
                Some(
                    pairs
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[re, im]| C64::new(re, im))
                        .collect(),
                )
            };
            Box::new(CoilWhitening {
                committed,
                source: op.getattr("source")?.extract()?,
                non_coil: op.getattr("_non_coil_keys")?.extract()?,
            })
        }
        "CoilCombineTransform" => {
            let method: String = op.getattr("method")?.extract()?;
            let method = match method.as_str() {
                "rss" => Method::Rss,
                "rss_image" => Method::RssImage,
                "rss_per_channel" => Method::RssPerChannel,
                "sense" => Method::Sense,
                other => return Err(PyValueError::new_err(format!("Unknown method: {other}"))),
            };
            let real: String = op.getattr("_real_input")?.extract()?;
            let real_input = match real.as_str() {
                "even_channels_are_pairs" => RealInput::EvenChannelsArePairs,
                "refuse" => RealInput::Refuse,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "CoilCombineTransform _real_input must be 'even_channels_are_pairs' or \
                         'refuse', got {other:?}"
                    )));
                }
            };
            Box::new(CoilCombine {
                method,
                keys: op.getattr("keys")?.extract()?,
                sensitivity_key: op.getattr("sensitivity_key")?.extract()?,
                groups: op.getattr("channel_groups")?.extract()?,
                real_input,
            })
        }
        "ImageNormalizationTransform" => {
            let c = op.getattr("spec")?.getattr("config")?;
            let name: String = c.getattr("strategy")?.getattr("value")?.extract()?;
            let eps: f64 = c.getattr("eps")?.extract()?;
            let out_range: (f64, f64) = c.getattr("out_range")?.extract()?;
            let strategy = match name.as_str() {
                "none" => Strategy::None,
                "percentile" => Strategy::Percentile {
                    q: c.getattr("percentile")?.extract()?,
                    eps,
                    out_range,
                    clamp: c.getattr("clamp")?.extract()?,
                    min_scale: c.getattr("min_scale")?.extract()?,
                },
                "zscore" => Strategy::Zscore { eps },
                "minmax" => Strategy::Minmax { out_range, eps },
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown normalization strategy: {other}"
                    )));
                }
            };
            let zero_std = match op.getattr("_zero_std")?.extract::<String>()?.as_str() {
                "add_eps" => ZeroStd::AddEps,
                "refuse" => ZeroStd::Refuse,
                other => return Err(PyValueError::new_err(format!("_zero_std {other:?}"))),
            };
            let magnitude = match op.getattr("_magnitude")?.extract::<String>()?.as_str() {
                "owner_layouts" => Magnitude::OwnerLayouts,
                "abs" => Magnitude::Abs,
                other => return Err(PyValueError::new_err(format!("_magnitude {other:?}"))),
            };
            Box::new(ImageNormalization {
                strategy,
                source: op.getattr("spec")?.getattr("source")?.extract()?,
                zero_std,
                magnitude,
            })
        }
        "KSpaceNormalizationTransform" => {
            let spec = op.getattr("spec")?;
            let pe: Option<i64> = spec.getattr("phase_encode_axis")?.extract()?;
            let domain = match spec.getattr("scale_domain")?.extract::<String>()?.as_str() {
                "kspace" => Domain::Kspace,
                "image" => Domain::Image,
                "acs" => Domain::Acs {
                    rows: pe == Some(-2),
                },
                "acs_window" => Domain::AcsWindow,
                other => return Err(PyValueError::new_err(format!("scale_domain {other:?}"))),
            };
            let patch = match op.getattr("_patch_dims")?.extract::<String>()?.as_str() {
                "owner_magnitude_shape" => PatchDims::OwnerMagnitudeShape,
                "spatial" => PatchDims::Spatial,
                other => return Err(PyValueError::new_err(format!("_patch_dims {other:?}"))),
            };
            Box::new(KSpaceNormalization {
                scale: ScaleSpec {
                    percentile: spec.getattr("percentile")?.extract()?,
                    eps: spec.getattr("eps")?.extract()?,
                    log_scaling: spec.getattr("log_scaling")?.extract()?,
                    center_fraction: spec.getattr("center_fraction")?.extract()?,
                    domain,
                    patch,
                },
                input_reference: spec.getattr("scale_reference")?.extract::<String>()? == "input",
            })
        }
        "NoiseGateTransform" => Box::new(NoiseGate {
            keys: op.getattr("keys")?.extract()?,
            percentile: op.getattr("threshold_percentile")?.extract()?,
            mask_value: op.getattr("mask_value")?.extract()?,
        }),
        "RetrospectiveImageUndersampling" => {
            let given = over(o, "mask")?
                .map(|m| {
                    let flat = m.call_method0("flatten")?.call_method0("tolist")?;
                    let v: Vec<f64> = flat.extract()?;
                    Ok::<_, PyErr>(v.iter().map(|&x| u8::from(x != 0.0)).collect::<Vec<u8>>())
                })
                .transpose()?;
            Box::new(ImageUndersampling {
                acceleration: op.getattr("acceleration")?.extract()?,
                center_fraction: op.getattr("center_fraction")?.extract()?,
                mask_type: op.getattr("mask_type")?.getattr("value")?.extract()?,
                image_key: op.getattr("image_key")?.extract()?,
                given,
            })
        }
        "AcquiredMeasurement" => {
            let pe_last = op.getattr("phase_encode_axis")?.eq(-1)?;
            Box::new(AcquiredMeasurement { pe_last })
        }
        "ESPIRiTSensitivityTransform" => {
            let core: PyRef<'_, EspiritCacheCore> = op.getattr("_native_cache")?.extract()?;
            Box::new(EspiritSensitivity {
                acs_size: op.getattr("acs_size")?.extract()?,
                kernel_size: op.getattr("kernel_size")?.extract()?,
                eigen_threshold: op.getattr("eigen_threshold")?.extract()?,
                keys: op.getattr("keys")?.extract()?,
                strict: op.getattr("strict")?.extract()?,
                cache: core.cache.clone(),
            })
        }
        "KeptMeasurementCheck" => Box::new(KeptMeasurementCheck),
        "KSpaceTruncation" => {
            let size: (usize, usize) = op.getattr("size")?.extract()?;
            Box::new(KSpaceTruncation {
                size,
                kspace_dataset: op.getattr("kspace_dataset")?.extract()?,
            })
        }
        "PhysicsInformedMasking" => {
            let core: PyRef<'_, LoaderMaskCore> = op.getattr("_native_mask")?.extract()?;
            let given = over(o, "mask")?
                .map(|m| {
                    m.call_method0("flatten")?
                        .call_method0("tolist")?
                        .extract::<Vec<f32>>()
                })
                .transpose()?;
            Box::new(PhysicsMasking {
                mask: core.inner.clone(),
                given,
            })
        }
        "PhysicsSynchronization" => Box::new(PhysicsSynchronization {
            source_key: op.getattr("source_key")?.extract()?,
            kspace_key: op.getattr("kspace_key")?.extract()?,
        }),
        "ScoutAcquisitionTransform" => Box::new(ScoutAcquisition {
            resolution: op.getattr("scout_resolution")?.extract()?,
            image_domain: op.getattr("domain")?.eq("image")?,
            keys: op.getattr("keys")?.extract()?,
        }),
        "SVDCoilCompressionOnInput" | "svd_coil_compression" => {
            let solver: String = op.getattr("basis_solver")?.extract()?;
            Box::new(SvdCompression {
                k: op.getattr("num_virtual_coils")?.extract()?,
                lines: op.getattr("calibration_lines")?.extract()?,
                solver: Solver::parse(&solver).map_err(|e| PyValueError::new_err(e.to_string()))?,
                non_coil: op.getattr("_non_coil_keys")?.extract()?,
            })
        }
        other => {
            return Err(PyKeyError::new_err(format!(
                "no plane stage is registered as {other:?}"
            )));
        }
    })
}
