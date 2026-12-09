//! Project stages past `stage_args_project_b` (family 6 and `SmartGeometricStandardization`),
//! by class name.
//! Peak memory: the stage arguments.

use super::super::super::transforms::project::graph_encoding::GraphEncoding;
use super::super::super::transforms::project::homomorphic::{Correction, Decomposition};
use super::super::super::transforms::project::phase_residual::PhaseResidual;
use super::super::super::transforms::project::slice_profile::{Profile, SliceProfile};
use super::super::super::transforms::project::smart_geometric::SmartGeometric;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::stage_args_project_check::known_keys;
use super::stages::Plan;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A misspelt parity key must raise, not fall back to the stage's own draws.
fn given_keys(kind: &str, o: Option<&Bound<'_, PyDict>>, allowed: &[&str]) -> PyResult<()> {
    o.map_or(Ok(()), |o| known_keys(kind, o, allowed))
}

fn profile(name: &str) -> PyResult<Profile> {
    Profile::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!("SliceProfileTransform has no profile {name:?}"))
    })
}

pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    Ok(match sk {
        K::GraphEncodingTransform => Box::new(GraphEncoding {
            k_neighbors: op.getattr("k_neighbors")?.extract()?,
            max_nodes: op.getattr("max_nodes")?.extract()?,
            normalize_coords: op.getattr("normalize_coords")?.extract()?,
            run_seed: op.getattr("run_seed")?.extract()?,
        }),
        K::HomomorphicBiasFieldDecomposition => Box::new(Decomposition {
            epsilon: op.getattr("epsilon")?.extract()?,
            smoothness: op.getattr("smoothness")?.extract()?,
            kernel_size: op.getattr("kernel_size")?.extract()?,
            image_key: op.getattr("image_key")?.extract()?,
            bias_key: op.getattr("store_bias_key")?.extract()?,
            anatomy_key: op.getattr("store_anatomy_key")?.extract()?,
            enabled: op.getattr("enabled")?.extract()?,
        }),
        K::HomomorphicBiasFieldCorrection => Box::new(Correction {
            smoothness: op.getattr("smoothness")?.extract()?,
            kernel_size: op.getattr("kernel_size")?.extract()?,
            foreground_fraction: op.getattr("foreground_fraction")?.extract()?,
            image_key: op.getattr("image_key")?.extract()?,
            store_bias_key: op.getattr("store_bias_key")?.extract()?,
        }),
        K::PhaseResidualTransform => Box::new(PhaseResidual {
            kernel_size: op.getattr("kernel_size")?.extract()?,
            keys: op.getattr("keys")?.extract()?,
            output_key: op.getattr("output_key")?.extract()?,
        }),
        K::SliceProfileTransform => {
            let profile = profile(&op.getattr("profile")?.extract::<String>()?)?;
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
        K::SmartGeometricStandardization => {
            let t: Vec<usize> = op.getattr("target_shape")?.extract()?;
            let target: [usize; 2] = t.as_slice().try_into().map_err(|_| {
                PyValueError::new_err(format!(
                    "SmartGeometricStandardization target_shape[:2] must hold (H, W); got {t:?}"
                ))
            })?;
            Box::new(SmartGeometric { target })
        }
        K::Sim2RankDegradation => {
            given_keys(kind, o, &["theta", "master_seed", "draws"])?;
            Box::new(super::stage_args_sim2rank::sim2rank(op, o)?)
        }
        K::DigitalTwinDegradation => {
            given_keys(kind, o, &["master_seed"])?;
            Box::new(super::stage_args_digital_twin::digital_twin(op, o)?)
        }
        _ => return super::stage_args_project_d::stage(kind, sk, op, o),
    })
}
