//! Project stages past `stage_args_project_b` (family 6 and `SmartGeometricStandardization`),
//! by class name.
//! Peak memory: the stage arguments.

use super::super::super::sample::pyrepr;
use super::super::super::transforms::project::b0_distortion::{B0Distortion, Given};
use super::super::super::transforms::project::graph_encoding::GraphEncoding;
use super::super::super::transforms::project::homomorphic::{Correction, Decomposition};
use super::super::super::transforms::project::intensity_aug::{
    Fields, Kind, RicianNoise, ScaleAug,
};
use super::super::super::transforms::project::lesion::{Lesion, SyntheticLesion};
use super::super::super::transforms::project::marker::SyntheticMarker;
use super::super::super::transforms::project::motion_blur::MotionBlur;
use super::super::super::transforms::project::phase_residual::PhaseResidual;
use super::super::super::transforms::project::resolution::ResolutionDegradation;
use super::super::super::transforms::project::slice_profile::{Profile, SliceProfile};
use super::super::super::transforms::project::smart_geometric::SmartGeometric;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::stage_args_project_check::known_keys;
use super::stages::{Plan, over, select};
use pyo3::exceptions::PyValueError;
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

/// A misspelt parity key must raise, not fall back to the stage's own draws.
fn given_keys(kind: &str, o: Option<&Bound<'_, PyDict>>, allowed: &[&str]) -> PyResult<()> {
    o.map_or(Ok(()), |o| known_keys(kind, o, allowed))
}

fn profile(name: &str) -> PyResult<Profile> {
    Profile::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!("SliceProfileTransform has no profile {name:?}"))
    })
}

/// `ResolutionDegradation` with one `SliceProfileTransform(decimate=False)` per thickness.
fn resolution<'py>(
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
) -> PyResult<ResolutionDegradation> {
    let thicknesses: Vec<f64> = op.getattr("thicknesses")?.extract()?;
    // The owner reads `profile` only through a thickness's `SliceProfileTransform`.
    let p = match thicknesses.is_empty() {
        true => Profile::SincGauss,
        false => profile(&op.getattr("profile")?.extract::<String>()?)?,
    };
    let keys: Vec<String> = op.getattr("keys")?.extract()?;
    let profiles = thicknesses
        .iter()
        .map(|&t| SliceProfile {
            profile: p,
            thickness_mm: t,
            thickness_text: pyrepr::float(t),
            kernel_length: if p == Profile::Slr { 33 } else { 21 },
            decimate: false,
            z_axis: 3,
            keys: keys.clone(),
        })
        .collect();
    Ok(ResolutionDegradation {
        fractions: op.getattr("fractions")?.extract()?,
        thicknesses,
        keys,
        profiles,
        run_seed: op.getattr("run_seed")?.extract()?,
        given: over(o, "indices")?.map(|v| v.extract()).transpose()?,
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
        K::RandomBrightness | K::RandomContrast => {
            let (k, attr) = if sk == K::RandomBrightness {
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
        K::RandomRicianNoise => Box::new(RicianNoise {
            sigma: op.getattr("noise_level")?.extract()?,
            select: select(op)?,
            given: fields(over(o, "fields")?)?,
        }),
        K::RandomB0Distortion => {
            given_keys(kind, o, &["field", "noise", "u"])?;
            let flat = |v: Bound<'py, PyAny>| -> PyResult<Vec<f32>> {
                v.call_method0("flatten")?.call_method0("tolist")?.extract()
            };
            let given = match (over(o, "field")?, over(o, "noise")?) {
                (Some(f), _) => Some(Given::Field(flat(f)?)),
                (None, Some(n)) => {
                    let u = over(o, "u")?
                        .ok_or_else(|| PyValueError::new_err("given noise needs its uniform u"))?;
                    Some(Given::Draws(flat(n)?, u.extract()?))
                }
                (None, None) => None,
            };
            Box::new(B0Distortion {
                max_displacement: op.getattr("max_displacement")?.extract()?,
                select: select(op)?,
                given,
            })
        }
        K::RandomMotionBlur => {
            given_keys(kind, o, &["direction"])?;
            Box::new(MotionBlur {
                intensity: op.getattr("motion_intensity")?.extract()?,
                kernel_size: op.getattr("blur_kernel_size")?.extract()?,
                select: select(op)?,
                instance: op.getattr("instance_key")?.extract()?,
                given: over(o, "direction")?
                    .map(|v| v.call_method0("tolist")?.extract::<[f32; 3]>())
                    .transpose()?,
            })
        }
        K::SyntheticMarkerTransform => Box::new(SyntheticMarker {
            num_markers: op.getattr("num_markers")?.extract()?,
            sigma_px: op.getattr("sigma_px")?.extract()?,
            amplitude: op.getattr("amplitude")?.extract()?,
            seed: op.getattr("seed")?.extract()?,
            run_seed: op.getattr("run_seed")?.extract()?,
            given: over(o, "centres")?
                .map(|v| v.call_method0("flatten")?.call_method0("tolist")?.extract())
                .transpose()?,
        }),
        K::SyntheticLesionTransform => Box::new(SyntheticLesion {
            shifts: [
                op.getattr("d_rho")?.extract()?,
                op.getattr("d_t1")?.extract()?,
                op.getattr("d_t2")?.extract()?,
            ],
            n_lesions: op.getattr("n_lesions")?.extract()?,
            radius_voxels: op.getattr("radius_voxels")?.extract()?,
            intensity_jitter: op.getattr("intensity_jitter")?.extract()?,
            keys: op.getattr("keys")?.extract()?,
            require_tissue_params: op.getattr("require_tissue_params")?.extract()?,
            seed: op.getattr("seed")?.extract()?,
            run_seed: op.getattr("run_seed")?.extract()?,
            given: over(o, "lesions")?
                .map(|v| -> PyResult<Vec<Lesion>> {
                    let rows: Vec<[f64; 5]> = v.call_method0("tolist")?.extract()?;
                    Ok(rows
                        .into_iter()
                        .map(|r| Lesion {
                            frac: [r[0], r[1], r[2]],
                            radius: r[3],
                            amp: r[4],
                        })
                        .collect())
                })
                .transpose()?,
        }),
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
        K::ResolutionDegradation => {
            given_keys(kind, o, &["indices"])?;
            Box::new(resolution(op, o)?)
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
