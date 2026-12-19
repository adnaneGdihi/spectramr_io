//! Python bindings of `kernels/select`: any C-contiguous numpy array is read flattened and
//! borrowed; top-k, k-th value and argsort write caller-owned outputs. The GIL is released around
//! the work. Top-k, k-th value and argsort are production bindings (`spectramr_io.select` calls
//! them for CPU tensors); the quantile, percentile and min/max owners stay parity-only.

#[cfg(feature = "parity")]
use super::super::kernels::math::Real;
use super::super::kernels::select;
use super::super::kernels::select::Ordered;
use super::plane::err;
use super::plane::{dispatch, dtype_name, no_overlap};
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::conversion::IntoPyObjectExt;
use pyo3::prelude::*;

fn kth_t<'py, T: Ordered + Element + IntoPyObjectExt<'py>>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<Py<PyAny>> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    if k == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "k is 1-based (torch.kthvalue)",
        ));
    }
    let v = py.detach(|| {
        let mut scratch = s.to_vec();
        select::kth(s, k - 1, &mut scratch)
    });
    v.map_err(err)?.into_py_any(py)
}

/// `torch.kthvalue(x.flatten(), k).values` (k 1-based; NaN is the largest value).
#[pyfunction]
fn kth_value(py: Python<'_>, x: &Bound<'_, PyAny>, k: usize) -> PyResult<Py<PyAny>> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "kth_value", |T| kth_t::<T>(py, x, k), [
        f32 => "float32", f64 => "float64", i8 => "int8", i16 => "int16", i32 => "int32",
        i64 => "int64", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    ])
}

fn kth_into_t<T: Ordered + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    k: usize,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut o: PyReadwriteArrayDyn<'_, T> = out.extract()?;
    let s = super::c_slice("x", &a)?;
    let os = super::c_slice_mut("out", &mut o)?;
    if k == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "k is 1-based (torch.kthvalue)",
        ));
    }
    py.detach(|| select::kth_rows_into(s, k - 1, os))
        .map_err(err)
}

/// `torch.kthvalue(x.reshape(len(out), -1), k, dim=-1).values` into `out` (x's dtype, one value
/// per row; k 1-based; NaN is the largest value).
#[pyfunction]
fn kth_value_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    k: usize,
) -> PyResult<()> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "kth_value_into", |T| kth_into_t::<T>(py, x, out, k), [
        f32 => "float32", f64 => "float64", i8 => "int8", i16 => "int16", i32 => "int32",
        i64 => "int64", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    ])
}

#[cfg(feature = "parity")]
fn quantile_t<T: Real + Ordered + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    q: f64,
    m: usize,
) -> PyResult<f64> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    py.detach(|| select::quantile_torch_threads(s, q, m, 1).map(<T as Real>::to_f64))
        .map_err(err)
}

/// `core/quantile.py::robust_quantile(x, q, max_elems=max_elems)` (float32/float64), as a float.
#[pyfunction]
#[pyo3(signature = (x, q, max_elems=select::QUANTILE_MAX_ELEMS))]
#[cfg(feature = "parity")]
fn quantile_torch(py: Python<'_>, x: &Bound<'_, PyAny>, q: f64, max_elems: usize) -> PyResult<f64> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "quantile_torch", |T| quantile_t::<T>(py, x, q, max_elems), [
        f32 => "float32", f64 => "float64",
    ])
}

/// Set the rank rule of `quantile_torch` to the installed torch's; `in_dtype` is
/// `core/quantile.py::_torch_ranks_in_input_dtype()` (`core/native_extension.py` passes it).
#[pyfunction]
fn set_quantile_rank_rule(in_dtype: bool) {
    select::quantile::set_torch_ranks_in_input_dtype(in_dtype);
}

/// The rank rule in force: True torch <= 2.13, False 2.14, None never set.
#[pyfunction]
fn quantile_rank_rule() -> Option<bool> {
    select::quantile::torch_ranks_in_input_dtype()
}

#[cfg(feature = "parity")]
fn percentile_t<T: Real + Ordered + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    p: &[f64],
) -> PyResult<Vec<f64>> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    py.detach(|| {
        let mut out = vec![0.0; p.len()];
        select::percentile_numpy(s, p, &mut out).map(|_| out)
    })
    .map_err(err)
}

/// `np.percentile(x, tuple(percentiles))` (linear, float64 results), as `RescaleIntensity` calls it.
#[pyfunction]
#[cfg(feature = "parity")]
fn percentile_numpy(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    percentiles: Vec<f64>,
) -> PyResult<Vec<f64>> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "percentile_numpy", |T| percentile_t::<T>(py, x, &percentiles), [
        f32 => "float32", f64 => "float64",
    ])
}

#[cfg(feature = "parity")]
fn min_max_t<'py, T: Ordered + Element + IntoPyObjectExt<'py>>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    let (lo, hi) = py.detach(|| select::min_max(s)).map_err(err)?;
    Ok((lo.into_py_any(py)?, hi.into_py_any(py)?))
}

/// `(x.min(), x.max())`; NaN when any element is NaN.
#[pyfunction]
#[cfg(feature = "parity")]
fn min_max(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "min_max", |T| min_max_t::<T>(py, x), [
        f32 => "float32", f64 => "float64", i8 => "int8", i16 => "int16", i32 => "int32",
        i64 => "int64", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    ])
}

fn topk_t<T: Ordered + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    largest: bool,
    rows: usize,
) -> PyResult<()> {
    no_overlap(py, x, values)?;
    no_overlap(py, x, indices)?;
    no_overlap(py, values, indices)?;
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut v: PyReadwriteArrayDyn<'_, T> = values.extract()?;
    let mut i: PyReadwriteArrayDyn<'_, i64> = indices.extract()?;
    let s = super::c_slice("x", &a)?;
    let vs = super::c_slice_mut("values", &mut v)?;
    let is = super::c_slice_mut("indices", &mut i)?;
    py.detach(|| select::topk_rows_into(s, rows, largest, vs, is))
        .map_err(err)
}

/// `torch.topk(x.reshape(rows, -1), k, dim=-1, largest, sorted=True)` into `values` (x's dtype)
/// and `indices` (int64, into the row), both `rows * k` long. Ties come back in index order (lower
/// first, for largest and smallest alike); NaN is the largest value.
#[pyfunction]
#[pyo3(signature = (x, values, indices, largest=true, rows=1))]
fn topk_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    largest: bool,
    rows: usize,
) -> PyResult<()> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "topk_into", |T| topk_t::<T>(py, x, values, indices, largest, rows), [
        f32 => "float32", f64 => "float64", i8 => "int8", i16 => "int16", i32 => "int32",
        i64 => "int64", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    ])
}

fn argsort_t<T: Ordered + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    rows: usize,
    descending: bool,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut o: PyReadwriteArrayDyn<'_, i64> = out.extract()?;
    let s = super::c_slice("x", &a)?;
    let os = super::c_slice_mut("out", &mut o)?;
    py.detach(|| select::argsort_rows_into(s, rows, descending, os))
        .map_err(err)
}

/// `torch.sort(x.reshape(rows, -1), dim=-1, descending, stable=True).indices` into `out` (int64,
/// same size); rows=1 ascending is `np.argsort(x.flatten(), kind="stable")`. NaN is the largest.
#[pyfunction]
#[pyo3(signature = (x, out, rows=1, descending=false))]
fn argsort_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    rows: usize,
    descending: bool,
) -> PyResult<()> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "argsort_into", |T| argsort_t::<T>(py, x, out, rows, descending), [
        f32 => "float32", f64 => "float64", i8 => "int8", i16 => "int16", i32 => "int32",
        i64 => "int64", u8 => "uint8", u16 => "uint16", u32 => "uint32", u64 => "uint64",
    ])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kth_value, m)?)?;
    m.add_function(wrap_pyfunction!(kth_value_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(quantile_torch, m)?)?;
    m.add_function(wrap_pyfunction!(set_quantile_rank_rule, m)?)?;
    m.add_function(wrap_pyfunction!(quantile_rank_rule, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(percentile_numpy, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(min_max, m)?)?;
    m.add_function(wrap_pyfunction!(topk_into, m)?)?;
    m.add_function(wrap_pyfunction!(argsort_into, m)?)?;
    Ok(())
}
