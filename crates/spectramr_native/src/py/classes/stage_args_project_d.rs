//! Project stages past `stage_args_project_c` (family 6: the joint rotation, the
//! operator-consistent augmentation, the hardware unwarp, the ULF render), by class name; parity
//! injections (`given`) are refused when misspelt.
//! Peak memory: the stage arguments (the unwarp's basis blocks, the augmentation's noise factor).

use super::super::super::kernels::linalg::C64;
use super::super::super::sample::layout::PeAxis;
use super::super::super::transforms::project::hardware_field::Block;
use super::super::super::transforms::project::hardware_unwarp::HardwareUnwarp;
use super::super::super::transforms::project::joint_rotation::{Element, JointRotation};
use super::super::super::transforms::project::operator_consistent::{Given, OperatorConsistent};
use super::super::super::transforms::project::operator_sim::{self, Group};
use super::super::super::transforms::project::qmap_ulf::QmapUlf;
use super::super::super::transforms::project::qmap_ulf_draws::UlfDraws;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::super::plane::err;
use super::stage_args_project_check::known_keys;
use super::stages::over;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A complex tensor's values as float64 pairs (`view_as_real(...).flatten().tolist()`).
fn complex_values(t: &Bound<'_, PyAny>) -> PyResult<Vec<C64>> {
    let torch = t.py().import("torch")?;
    let pairs: Vec<f64> = torch
        .call_method1(
            "view_as_real",
            (t.call_method1("to", (torch.getattr("complex128")?,))?,),
        )?
        .call_method0("flatten")?
        .call_method0("tolist")?
        .extract()?;
    Ok(pairs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| C64::new(re, im))
        .collect())
}

fn rotation(op: &Bound<'_, PyAny>, o: Option<&Bound<'_, PyDict>>) -> PyResult<JointRotation> {
    let group: String = op.getattr("group")?.extract()?;
    let dist: String = op.getattr("angle_distribution")?.extract()?;
    let given = match (over(o, "angle")?, over(o, "shift")?) {
        (None, None) => None,
        (Some(a), s) => Some(Element {
            angle: a.extract()?,
            shift: s.map(|s| s.extract()).transpose()?.unwrap_or((0, 0)),
        }),
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "JointKSpaceImageRotation parity injection needs the angle with the shift",
            ));
        }
    };
    Ok(JointRotation {
        se2: JointRotation::parse(&group, &dist).map_err(err)?,
        max_shift_px: op.getattr("max_shift_px")?.extract()?,
        seed: op.getattr("seed")?.extract()?,
        run_seed: op.getattr("run_seed")?.extract()?,
        include_keys: op.getattr("include_keys")?.extract()?,
        given,
    })
}

fn augmentation(
    op: &Bound<'_, PyAny>,
    o: Option<&Bound<'_, PyDict>>,
) -> PyResult<OperatorConsistent> {
    let groups = (op.getattr("groups")?.try_iter()?)
        .map(|g| {
            let v: String = g?.getattr("value")?.extract()?;
            Group::parse(&v).map_err(err)
        })
        .collect::<PyResult<Vec<Group>>>()?;
    let given = match (over(o, "element")?, over(o, "noise")?) {
        (None, None) => None,
        (Some(e), Some(n)) => {
            let (g, shift): (String, (i64, i64)) = e.extract()?;
            let group = Group::parse(&g).map_err(err)?;
            let noise: Bound<'_, PyDict> = n.cast_into()?;
            let noise = (noise.iter())
                .map(|(k, v)| Ok((k.extract::<String>()?, complex_values(&v)?)))
                .collect::<PyResult<Vec<_>>>()?;
            Some(Given {
                element: operator_sim::Element { group, shift },
                noise,
            })
        }
        _ => {
            return Err(PyValueError::new_err(
                "OperatorConsistentAugmentation parity injection needs both element and noise",
            ));
        }
    };
    Ok(OperatorConsistent {
        groups,
        sigma: op.getattr("sigma")?.extract()?,
        max_shift: op.getattr("max_shift")?.extract()?,
        pe: PeAxis::parse(&op.getattr("pe_axis")?.extract::<String>()?).map_err(err)?,
        kspace_keys: op.getattr("kspace_keys")?.extract()?,
        source_key: op.getattr("source_key")?.extract()?,
        run_seed: op.getattr("run_seed")?.extract()?,
        chol: complex_values(&op.getattr("_noise_chol")?)?,
        noise_scale: op.getattr("_noise_scale")?.extract()?,
        non_coil: op.getattr("_non_coil_keys")?.extract()?,
        given,
    })
}

fn unwarp(op: &Bound<'_, PyAny>) -> PyResult<HardwareUnwarp> {
    let blocks = (op.getattr("_blocks")?.try_iter()?)
        .map(|b| {
            let (exps, poly, coeffs): (Vec<[u32; 3]>, Vec<f64>, Vec<f64>) = b?.extract()?;
            if poly.len() != exps.len() * coeffs.len() {
                return Err(PyValueError::new_err(format!(
                    "HardwareUnwarp block: {} polynomial values for {} fields of {} monomials",
                    poly.len(),
                    coeffs.len(),
                    exps.len()
                )));
            }
            Ok(Block { exps, poly, coeffs })
        })
        .collect::<PyResult<Vec<Block>>>()?;
    Ok(HardwareUnwarp {
        image_key: op.getattr("image_key")?.extract()?,
        apply_jacobian: op.getattr("apply_jacobian")?.extract()?,
        displacement_key: op.getattr("displacement_key")?.extract()?,
        chunk_size: op.getattr("chunk_size")?.extract()?,
        blocks,
        center: op.getattr("_center")?.extract()?,
    })
}

fn ulf(op: &Bound<'_, PyAny>, o: Option<&Bound<'_, PyDict>>) -> PyResult<QmapUlf> {
    let given = over(o, "draws")?
        .map(|d| {
            let v: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = d.extract()?;
            Ok::<_, PyErr>(
                v.into_iter()
                    .map(|(re, im, u)| UlfDraws { re, im, u })
                    .collect(),
            )
        })
        .transpose()?;
    let freqs: Vec<f64> = op.getattr("_emi_frequencies")?.extract()?;
    let amps: Vec<f64> = op.getattr("_emi_amplitudes")?.extract()?;
    if freqs.len() != amps.len() {
        return Err(PyValueError::new_err(format!(
            "SimulateULFFromQMaps: {} EMI frequencies for {} amplitudes",
            freqs.len(),
            amps.len()
        )));
    }
    let get = |k: &str| -> PyResult<String> { op.getattr(k)?.extract() };
    let enable_maxwell: bool = op.getattr("enable_maxwell")?.extract()?;
    let zero: bool = op.getattr("_maxwell_is_zero")?.extract()?;
    Ok(QmapUlf {
        b0_source: op.getattr("b0_source")?.extract()?,
        b0_target: op.getattr("b0_target")?.extract()?,
        maps: [get("rho_map")?, get("t1_map")?, get("t2_map")?],
        output_image: get("output_image")?,
        render_target: op.getattr("render_target")?.extract()?,
        target_image: get("target_image")?,
        beta: op.getattr("beta")?.extract()?,
        gamma_t2: op.getattr("gamma_t2")?.extract()?,
        tr: op.getattr("tr")?.extract()?,
        te: op.getattr("te")?.extract()?,
        alpha: op.getattr("_alpha")?.extract()?,
        enable_noise: op.getattr("enable_noise")?.extract()?,
        enable_emi: op.getattr("enable_emi")?.extract()?,
        maxwell: enable_maxwell && !zero,
        thermal_scale: op.getattr("_thermal_scale")?.extract()?,
        emi: freqs.into_iter().zip(amps).collect(),
        run_seed: op.getattr("run_seed")?.extract()?,
        given,
    })
}

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
) -> PyResult<Box<dyn Stage>> {
    Ok(match sk {
        K::JointKSpaceImageRotation => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &["angle", "shift"]))?;
            Box::new(rotation(op, o)?)
        }
        K::OperatorConsistentAugmentation => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &["element", "noise"]))?;
            Box::new(augmentation(op, o)?)
        }
        K::HardwareUnwarp => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &[]))?;
            Box::new(unwarp(op)?)
        }
        K::SimulateULFFromQMaps => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &["draws"]))?;
            Box::new(ulf(op, o)?)
        }
        _ => {
            return Err(PyKeyError::new_err(format!(
                "no plane stage is registered as {kind:?}"
            )));
        }
    })
}
