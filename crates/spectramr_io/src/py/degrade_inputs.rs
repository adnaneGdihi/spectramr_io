//! `degrade_into(inputs=...)`: the named auxiliary inputs as [`Inputs`]. A value is a NumPy array
//! (float32/float64, complex64/complex128), a sequence of numbers (`voxel_mm`) or `None` (stated
//! absent); a nested dict (`qmaps`) becomes `qmaps.<name>` entries.

use super::super::degrade::inputs::{Input, InputShape, InputShapes, Inputs, Values};
use super::super::kernels::linalg::eigh::C64;
use super::plane::err;
use num_complex::Complex;
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn one(name: String, v: &Bound<'_, PyAny>) -> PyResult<Input> {
    let make = |shape: Vec<usize>, values| Input {
        name: name.clone(),
        shape,
        values,
    };
    if v.is_none() {
        return Ok(make(vec![], Values::None));
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let a = a.as_array();
        let r = match a.as_slice() {
            Some(s) => s.to_vec(),
            None => a.iter().copied().collect(),
        };
        return Ok(make(a.shape().to_vec(), Values::Real(r)));
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let a = a.as_array();
        // A dynamic-rank iterator costs several ns per value; a contiguous map takes the slice.
        let r = match a.as_slice() {
            Some(s) => s.iter().map(|&x| f64::from(x)).collect(),
            None => a.iter().map(|&x| f64::from(x)).collect(),
        };
        return Ok(make(a.shape().to_vec(), Values::Real(r)));
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, Complex<f64>>>() {
        let a = a.as_array();
        return Ok(make(
            a.shape().to_vec(),
            Values::Complex(a.iter().copied().collect()),
        ));
    }
    if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, Complex<f32>>>() {
        let a = a.as_array();
        let c = a
            .iter()
            .map(|z| C64::new(z.re as f64, z.im as f64))
            .collect();
        return Ok(make(a.shape().to_vec(), Values::Complex(c)));
    }
    if let Ok(s) = v.extract::<Vec<f64>>() {
        return Ok(make(vec![s.len()], Values::Real(s)));
    }
    Err(PyTypeError::new_err(format!(
        "input {name:?} must be a float32/float64/complex64/complex128 array, a sequence of \
         numbers or None; got {}",
        v.get_type().name()?
    )))
}

pub(super) fn inputs_of(d: Option<&Bound<'_, PyDict>>) -> PyResult<Inputs> {
    let mut given = Vec::new();
    for (k, v) in d.into_iter().flat_map(|d| d.iter()) {
        let name = k.extract::<String>()?;
        if let Ok(sub) = v.cast::<PyDict>() {
            for (m, a) in sub.iter() {
                given.push(one(format!("{name}.{}", m.extract::<String>()?), &a)?);
            }
        } else {
            given.push(one(name, &v)?);
        }
    }
    Inputs::new(given).map_err(err)
}

/// The shapes and kinds of `inputs=...` for sizing a workspace; no value is read.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn input_shapes_of(d: Option<&Bound<'_, PyDict>>) -> PyResult<InputShapes> {
    let mut given = Vec::new();
    for (k, v) in d.into_iter().flat_map(|d| d.iter()) {
        let name = k.extract::<String>()?;
        if let Ok(sub) = v.cast::<PyDict>() {
            for (m, a) in sub.iter() {
                given.push(shape_one(format!("{name}.{}", m.extract::<String>()?), &a)?);
            }
        } else {
            given.push(shape_one(name, &v)?);
        }
    }
    Ok(InputShapes::new(given))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn shape_one(name: String, v: &Bound<'_, PyAny>) -> PyResult<InputShape> {
    if v.is_none() {
        return Ok(InputShape {
            name,
            shape: vec![],
            complex: None,
        });
    }
    if let (Ok(shape), Ok(dt)) = (v.getattr("shape"), v.getattr("dtype")) {
        let complex = dt.getattr("kind")?.extract::<String>()? == "c";
        return Ok(InputShape {
            name,
            shape: shape.extract()?,
            complex: Some(complex),
        });
    }
    let n = v.len()?;
    Ok(InputShape {
        name,
        shape: vec![n],
        complex: Some(false),
    })
}
