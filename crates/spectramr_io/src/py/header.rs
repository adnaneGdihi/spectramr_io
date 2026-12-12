//! Python shims of `core/orientation.rs`: nibabel's `aff2axcodes`, `affines.apply_affine` and
//! `as_closest_canonical` (the array half, as numpy views, as nibabel returns them).

use super::core::geometry::Affine;
use super::core::orientation;
use super::plane::err;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// `numpy.ascontiguousarray(x, dtype=float64)`, whatever `x` is.
fn f64_of<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = x.py().import("numpy")?;
    let kw = PyDict::new(x.py());
    kw.set_item("dtype", "float64")?;
    np.call_method("ascontiguousarray", (x,), Some(&kw))
}

pub(super) fn affine_arg(name: &str, x: &Bound<'_, PyAny>) -> PyResult<Affine> {
    let a: PyReadonlyArrayDyn<'_, f64> = f64_of(x)?.extract()?;
    if a.shape() != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 4x4 affine, got shape {:?}",
            a.shape()
        )));
    }
    let v = a.as_slice()?;
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        row.copy_from_slice(&v[4 * i..4 * i + 4]);
    }
    Ok(out)
}

pub(super) fn affine_out<'py>(py: Python<'py>, a: &Affine) -> PyResult<Bound<'py, PyAny>> {
    let flat: Vec<f64> = a.iter().flatten().copied().collect();
    PyArray1::from_vec(py, flat)
        .reshape([4, 4])
        .map(Bound::into_any)
}

/// `nibabel.aff2axcodes(affine)`: `('R', 'A', 'S')` for the identity.
#[pyfunction]
fn axcodes<'py>(py: Python<'py>, affine: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let aff = affine_arg("affine", affine)?;
    let codes = orientation::axcodes(&aff).map_err(err)?;
    PyTuple::new(py, codes.map(String::from))
}

/// `nibabel.affines.apply_affine(aff, pts)`: `pts` has shape `(..., n)` for an `(m+1, n+1)`
/// affine, the result `(..., m)` in float64; the affine's bottom row is ignored.
#[pyfunction]
fn apply_affine<'py>(
    py: Python<'py>,
    aff: &Bound<'py, PyAny>,
    pts: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let a: PyReadonlyArrayDyn<'_, f64> = f64_of(aff)?.extract()?;
    let p: PyReadonlyArrayDyn<'_, f64> = f64_of(pts)?.extract()?;
    let (ash, psh) = (a.shape().to_vec(), p.shape().to_vec());
    if ash.len() != 2 || ash[0] < 2 || ash[1] < 2 {
        return Err(PyValueError::new_err(format!(
            "aff must be a 2-D affine of at least 2x2, got shape {ash:?}"
        )));
    }
    let (rows, cols) = (ash[0], ash[1]);
    if psh.last() != Some(&(cols - 1)) {
        return Err(PyValueError::new_err(format!(
            "pts must end in {} coordinates for an affine of shape {ash:?}, got shape {psh:?}",
            cols - 1
        )));
    }
    let (n, m) = (cols - 1, rows - 1);
    let (av, pv) = (a.as_slice()?, p.as_slice()?);
    let mut out = vec![0.0; pv.len() / n * m];
    py.detach(|| {
        for (src, dst) in pv.chunks_exact(n).zip(out.chunks_exact_mut(m)) {
            orientation::apply(av, rows, cols, src, dst);
        }
    });
    let mut shape = psh;
    *shape.last_mut().expect("checked non-empty") = m;
    Ok(PyArray1::from_vec(py, out).reshape(shape)?.into_any())
}

/// `(array, affine)` of `nibabel.as_closest_canonical`: the volume's first three axes flipped
/// and permuted to RAS+, as views of `array` (the array itself when it is already RAS+).
#[pyfunction]
fn canonical<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    affine: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let aff = affine_arg("affine", affine)?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape.len() < 3 {
        return Err(PyValueError::new_err(format!(
            "array must be 3-D or 4-D, got shape {shape:?}"
        )));
    }
    let plan = orientation::canonical(&aff, [shape[0], shape[1], shape[2]]).map_err(err)?;
    let Some(plan) = plan else {
        return Ok((array.clone(), affine_out(py, &aff)?));
    };
    let np = py.import("numpy")?;
    let mut out = array.clone();
    for (axis, flip) in plan.flips.iter().enumerate() {
        if *flip {
            out = np.call_method1("flip", (out, axis))?;
        }
    }
    let mut order: Vec<usize> = plan.perm.to_vec();
    order.extend(3..shape.len());
    let out = out.call_method1("transpose", (order,))?;
    Ok((out, affine_out(py, &plan.affine)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(axcodes, m)?)?;
    m.add_function(wrap_pyfunction!(apply_affine, m)?)?;
    m.add_function(wrap_pyfunction!(canonical, m)?)
}
