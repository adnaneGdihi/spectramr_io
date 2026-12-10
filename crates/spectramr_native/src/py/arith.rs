//! Bindings of the arithmetic kernels: elementwise ops, |z|, whole-array reductions and RSS.
//! Real float32 / float64 only; float16 raises as `data/volumes/precision.py::compute_real` does
//! (a held precision is lifted before anything computes on it).

use super::super::core::dtype::DType;
use super::super::core::names::{List, Names};
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::magnitude_into;
#[cfg(feature = "parity")]
use super::super::kernels::math::elementwise::{Unary, unary_into};
use super::super::kernels::math::reduce::{self, Ddof, rss_into};
use super::plane::{dtype_of, err, no_overlap, shape_of};
#[cfg(feature = "parity")]
use super::plane::{same_dtype, with_io};
use num_complex::Complex;
use numpy::Element;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn held_only(op: &str, dt: DType) -> PyErr {
    if dt == DType::F16 {
        return PyTypeError::new_err(format!(
            "{op} computes in float32 or float64 and got float16, a held precision; lift it first"
        ));
    }
    PyTypeError::new_err(format!("{op} takes float32 or float64, got {}", dt.name()))
}

fn shapes_match(x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let (a, b) = (shape_of(x)?, shape_of(out)?);
    if a != b {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: x {a:?} vs out {b:?}"
        )));
    }
    Ok(())
}

#[cfg(feature = "parity")]
fn unary_typed<T: Real + Element>(
    py: Python<'_>,
    op: Unary,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    with_io!(T, x, out, |src, dst, _shape| py
        .detach(|| unary_into(op, src, dst))
        .map_err(err))
}

/// One elementwise op (`abs`, `sqrt`, `sign`, `exp`, `log1p`, `expm1`, `scale_offset(a, b)`,
/// `clamp(a=lo, b=hi)`, `pow(a)`, `nan_to_num(a=nan, b=posinf, c=neginf)`) into `out`.
#[pyfunction]
#[pyo3(name = "unary_into", signature = (x, out, op, a=None, b=None, c=None))]
#[cfg(feature = "parity")]
fn unary_into_py(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    op: &str,
    a: Option<f64>,
    b: Option<f64>,
    c: Option<f64>,
) -> PyResult<()> {
    if op == "clamp" && a.is_none() && b.is_none() {
        return Err(PyValueError::new_err(
            "At least one of 'min' or 'max' must not be None",
        ));
    }
    let u = Unary::parse(op, a, b, c).map_err(err)?;
    no_overlap(py, x, out)?;
    shapes_match(x, out)?;
    match same_dtype(py, x, out)? {
        DType::F32 => unary_typed::<f32>(py, u, x, out),
        DType::F64 => unary_typed::<f64>(py, u, x, out),
        dt => Err(held_only(op, dt)),
    }
}

fn magnitude_typed<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let xr: numpy::PyReadonlyArrayDyn<'_, Complex<T>> = x.extract()?;
    let mut ow: numpy::PyReadwriteArrayDyn<'_, T> = out.extract()?;
    let (src, dst) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| magnitude_into(src, dst)).map_err(err)
}

/// torch's complex `abs` (hypot) of complex64 / complex128 `x` into a real `out`.
#[pyfunction]
fn complex_abs_into(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    no_overlap(py, x, out)?;
    shapes_match(x, out)?;
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (DType::C64, DType::F32) => magnitude_typed::<f32>(py, x, out),
        (DType::C128, DType::F64) => magnitude_typed::<f64>(py, x, out),
        (a, b) => Err(PyTypeError::new_err(format!(
            "complex_abs_into: {} -> {} is not complex -> real of one precision",
            a.name(),
            b.name()
        ))),
    }
}

#[derive(Clone, Copy)]
enum Red {
    Sum,
    Mean,
    Std,
    Min,
    Max,
}

const REDUCTIONS: Names<Red> = Names::pairs(
    &[
        ("sum", Red::Sum),
        ("mean", Red::Mean),
        ("std", Red::Std),
        ("min", Red::Min),
        ("max", Red::Max),
    ],
    "unknown reduction {name:?}; one of {legal}",
    List::Plain,
);

fn reduce_typed<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    op: &str,
    ddof: Ddof,
) -> PyResult<f64> {
    let xr: numpy::PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let src = super::c_slice("x", &xr)?;
    let t = super::plane::threads_of(None)?;
    let op = REDUCTIONS.parse(op).map_err(|r| err(r.into()))?;
    let r = py.detach(|| match op {
        Red::Sum => reduce::sum(src, t),
        Red::Mean => reduce::mean(src, t),
        Red::Std => reduce::std(src, ddof, t),
        Red::Min => reduce::min(src, t),
        Red::Max => reduce::max(src, t),
    });
    r.map(T::to_f64).map_err(err)
}

/// A whole-array reduction, returned as a Python float holding the dtype's value. `std` takes
/// `correction="unbiased"` (torch's default, n - 1) or `"population"` (numpy's default, n).
#[pyfunction]
#[pyo3(name = "reduce", signature = (x, op, correction="unbiased"))]
fn reduce_py(py: Python<'_>, x: &Bound<'_, PyAny>, op: &str, correction: &str) -> PyResult<f64> {
    let ddof = match correction {
        "unbiased" => Ddof::Unbiased,
        "population" => Ddof::Population,
        _ => {
            return Err(PyValueError::new_err(format!(
                "correction must be 'unbiased' or 'population', got {correction:?}"
            )));
        }
    };
    match dtype_of(py, "x", x)? {
        DType::F32 => reduce_typed::<f32>(py, x, op, ddof),
        DType::F64 => reduce_typed::<f64>(py, x, op, ddof),
        dt => Err(held_only(op, dt)),
    }
}

fn rss_typed<M: Elem + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    axis: usize,
) -> PyResult<()>
where
    M::R: Element,
{
    let xr: numpy::PyReadonlyArrayDyn<'_, M> = x.extract()?;
    let mut ow: numpy::PyReadwriteArrayDyn<'_, M::R> = out.extract()?;
    let shape = shape_of(x)?;
    let (src, dst) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| rss_into(src, &shape, axis, dst)).map_err(err)
}

/// `sqrt(sum(|x|**2, dim=axis))` into `out` (the shape of `x` without `axis`, or with it as 1).
#[pyfunction]
#[pyo3(name = "rss_into")]
fn rss_into_py(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    axis: isize,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let shape = shape_of(x)?;
    let nd = shape.len() as isize;
    let ax = if axis < 0 { axis + nd } else { axis };
    if ax < 0 || ax >= nd {
        return Err(PyValueError::new_err(format!(
            "axis {axis} out of range for {nd} dims"
        )));
    }
    let ax = ax as usize;
    let mut want = shape.clone();
    want.remove(ax);
    let mut keep = shape.clone();
    keep[ax] = 1;
    let got = shape_of(out)?;
    if got != want && got != keep {
        return Err(PyValueError::new_err(format!(
            "out has shape {got:?}, the result is {want:?}"
        )));
    }
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (DType::C64, DType::F32) => rss_typed::<Complex<f32>>(py, x, out, ax),
        (DType::C128, DType::F64) => rss_typed::<Complex<f64>>(py, x, out, ax),
        (DType::F32, DType::F32) => rss_typed::<f32>(py, x, out, ax),
        (DType::F64, DType::F64) => rss_typed::<f64>(py, x, out, ax),
        (a, b) => Err(PyTypeError::new_err(format!(
            "rss_into: {} -> {} unsupported",
            a.name(),
            b.name()
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(unary_into_py, m)?)?;
    m.add_function(wrap_pyfunction!(complex_abs_into, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_py, m)?)?;
    m.add_function(wrap_pyfunction!(rss_into_py, m)?)
}
