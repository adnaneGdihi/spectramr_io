//! The tensor helpers left outside the stages: the copy-on-write materialisation and the affine
//! origin shift. The stock operations' voxel work is `transforms::stage`.

use super::super::super::sample::geometry::shift;
use super::super::plane::affine_of;
use super::tensor::{alloc, readable, view};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A copy of `x` in a new Rust buffer (the copy-on-write materialisation).
#[pyfunction]
fn plane_clone<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    clone_tensor(x)
}

pub fn clone_tensor<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    alloc(x.py(), &x.getattr("dtype")?, &v.shape, |dst| {
        // SAFETY: `x` is held for the whole call.
        dst.copy_from_slice(unsafe { v.bytes() });
        Ok(())
    })
}

/// The affine with its origin moved to voxel `v`: crop passes `ini`, pad `-pad_ini`.
#[pyfunction]
fn plane_affine_shift<'py>(
    affine: PyReadonlyArray2<'py, f64>,
    v: [i64; 3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = shift(&affine_of(&affine)?, v);
    let rows: Vec<Vec<f64>> = s.iter().map(|r| r.to_vec()).collect();
    PyArray2::from_vec2(affine.py(), &rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_clone, m)?)?;
    m.add_function(wrap_pyfunction!(plane_affine_shift, m)?)
}
