//! Project stages past `stage_args_project_b` (family 6 and `SmartGeometricStandardization`),
//! by class name.
//! Peak memory: the stage arguments.

use super::super::super::transforms::project::homomorphic::{Correction, Decomposition};
use super::super::super::transforms::project::intensity_aug::{
    Fields, Kind, RicianNoise, ScaleAug,
};
use super::super::super::transforms::project::marker::SyntheticMarker;
use super::super::super::transforms::project::phase_residual::PhaseResidual;
use super::super::super::transforms::project::slice_profile::{Profile, SliceProfile};
use super::super::super::transforms::project::smart_geometric::SmartGeometric;
use super::super::super::transforms::stage::Stage;
use super::stages::{Plan, over, select};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Per-image normal fields `[(n_r, n_i), ...]` given as tensors.
fn fields(v: Option<Bound<'_, PyAny>>) -> PyResult<Option<Fields>> {
    v.map(|list| {
        list.try_iter()?
            .map(|pair| {
                let (a, b): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair?.extract()?;
                let flat = |t: Bound<'_, PyAny>| -> PyResult<Vec<f64>> {
                    t.call_method0("flatten")?.call_method0("tolist")?.extract()
                };
                Ok((flat(a)?, flat(b)?))
            })
            .collect()
    })
    .transpose()
}

pub fn stage<'py>(
    kind: &str,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    Ok(match kind {
        "RandomBrightness" | "RandomContrast" => {
            let (k, attr) = if kind == "RandomBrightness" {
                (Kind::Brightness, "brightness_range")
            } else {
                (Kind::Contrast, "contrast_range")
            };
            Box::new(ScaleAug {
                kind: k,
                range: op.getattr(attr)?.extract()?,
                select: select(op)?,
                given: over(o, "factors")?.map(|v| v.extract()).transpose()?,
            })
        }
        "RandomRicianNoise" => Box::new(RicianNoise {
            sigma: op.getattr("noise_level")?.extract()?,
            select: select(op)?,
            given: fields(over(o, "fields")?)?,
        }),
        "SyntheticMarkerTransform" => Box::new(SyntheticMarker {
            num_markers: op.getattr("num_markers")?.extract()?,
            sigma_px: op.getattr("sigma_px")?.extract()?,
            amplitude: op.getattr("amplitude")?.extract()?,
            seed: op.getattr("seed")?.extract()?,
            run_seed: op.getattr("run_seed")?.extract()?,
            given: over(o, "centres")?
                .map(|v| v.call_method0("flatten")?.call_method0("tolist")?.extract())
                .transpose()?,
        }),
        "HomomorphicBiasFieldDecomposition" => Box::new(Decomposition {
            epsilon: op.getattr("epsilon")?.extract()?,
            smoothness: op.getattr("smoothness")?.extract()?,
            kernel_size: op.getattr("kernel_size")?.extract()?,
            image_key: op.getattr("image_key")?.extract()?,
            bias_key: op.getattr("store_bias_key")?.extract()?,
            anatomy_key: op.getattr("store_anatomy_key")?.extract()?,
            enabled: op.getattr("enabled")?.extract()?,
        }),
        "HomomorphicBiasFieldCorrection" => Box::new(Correction {
            smoothness: op.getattr("smoothness")?.extract()?,
            kernel_size: op.getattr("kernel_size")?.extract()?,
            foreground_fraction: op.getattr("foreground_fraction")?.extract()?,
            image_key: op.getattr("image_key")?.extract()?,
            store_bias_key: op.getattr("store_bias_key")?.extract()?,
        }),
        "PhaseResidualTransform" => Box::new(PhaseResidual {
            kernel_size: op.getattr("kernel_size")?.extract()?,
            keys: op.getattr("keys")?.extract()?,
            output_key: op.getattr("output_key")?.extract()?,
        }),
        "SliceProfileTransform" => {
            let name: String = op.getattr("profile")?.extract()?;
            let profile = match name.as_str() {
                "sinc_gauss" => Profile::SincGauss,
                "gauss" => Profile::Gauss,
                "shinnar_le_roux" => Profile::Slr,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "SliceProfileTransform has no profile {other:?}"
                    )));
                }
            };
            let thickness = op.getattr("slice_thickness_mm")?;
            Box::new(SliceProfile {
                profile,
                thickness_mm: thickness.extract()?,
                thickness_text: thickness.str()?.extract()?,
                kernel_length: op.getattr("kernel_length")?.extract()?,
                decimate: op.getattr("decimate")?.extract()?,
                z_axis: op.getattr("z_axis")?.extract()?,
                keys: op.getattr("keys")?.extract()?,
            })
        }
        "SmartGeometricStandardization" => {
            let t: Vec<usize> = op.getattr("target_shape")?.extract()?;
            let target: [usize; 2] = t.as_slice().try_into().map_err(|_| {
                PyValueError::new_err(format!(
                    "SmartGeometricStandardization target_shape[:2] must hold (H, W); got {t:?}"
                ))
            })?;
            Box::new(SmartGeometric { target })
        }
        other => {
            return Err(PyKeyError::new_err(format!(
                "no plane stage is registered as {other:?}"
            )));
        }
    })
}
