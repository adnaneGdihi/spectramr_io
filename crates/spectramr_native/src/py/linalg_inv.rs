//! Python binding of `kernels/linalg/inv`: `linalg_inv_batch(a, out)`, the inverse of every
//! trailing `n x n` complex128 matrix of `a` into `out` (same shape). A singular matrix raises.
//! The GIL is released around the kernel.

use super::super::kernels::linalg::inv::invert_batch;
use super::plane::{err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (a, out, threads=None))]
fn linalg_inv_batch(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, a, out)?;
    let shape = shape_of(a)?;
    let n = match shape.as_slice() {
        [.., r, c] if r == c => *r,
        _ => return Err(PyValueError::new_err("a must be (..., n, n)")),
    };
    if shape_of(out)? != shape {
        return Err(PyValueError::new_err("out must have the shape of a"));
    }
    let ar: PyReadonlyArrayDyn<'_, Complex<f64>> = a.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<f64>> = out.extract()?;
    let (s, d) = (
        super::c_slice("a", &ar)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    let t = threads_of(threads)?;
    py.detach(|| invert_batch(s, n, d, t)).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linalg_inv_batch, m)?)
}
