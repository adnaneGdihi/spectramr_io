//! Python binding of `kernels/interp/area`: `F.interpolate(mode="area")` of float32 or float64
//! `[N, Z, Y, X]` volumes (a 1-D or 2-D plane is folded by the caller) into the caller's output.

use super::super::kernels::interp;
use super::plane::err;
use super::plane::{no_overlap, threads_of};
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn area_typed<T: Element + super::super::kernels::math::Real>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    t: usize,
) -> PyResult<()> {
    let x: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut out: PyReadwriteArrayDyn<'_, T> = out.extract()?;
    let (xs, os) = (x.shape().to_vec(), out.shape().to_vec());
    if xs.len() != 4 || os.len() != 4 || xs[0] != os[0] {
        return Err(PyValueError::new_err(format!(
            "area_into wants x [N, Z, Y, X], out [N, Zo, Yo, Xo]; got {xs:?}, {os:?}"
        )));
    }
    let s = super::c_slice("x", &x)?;
    let d = super::c_slice_mut("out", &mut out)?;
    py.detach(|| interp::area::area(s, [xs[0], xs[1], xs[2], xs[3]], [os[1], os[2], os[3]], d, t))
        .map_err(err)
}

/// `F.interpolate(x, size, mode="area")` of float32 or float64 `x` `[N, Z, Y, X]` into `out`
/// `[N, Zo, Yo, Xo]` of the same dtype.
#[pyfunction]
#[pyo3(signature = (x, out, threads=None))]
fn area_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    threads: Option<usize>,
) -> PyResult<()> {
    let t = threads_of(threads)?;
    no_overlap(py, x, out)?;
    if x.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok() {
        area_typed::<f32>(py, x, out, t)
    } else if x.extract::<PyReadonlyArrayDyn<'_, f64>>().is_ok() {
        area_typed::<f64>(py, x, out, t)
    } else {
        Err(PyTypeError::new_err(
            "area_into takes float32 or float64 arrays",
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(area_into, m)?)
}
