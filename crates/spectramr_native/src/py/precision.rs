//! Bindings of `sample/precision`: the plan's answers per dtype, the casts and the float16 pair
//! encoding, for parity against `data/precision.py` and `data/collation/device_lift.py`.

#[cfg(feature = "parity")]
use super::super::core::dtype::{DType, for_dtype};
#[cfg(feature = "parity")]
use super::super::core::half::F16;
use super::super::sample::precision;
#[cfg(feature = "parity")]
use super::super::sample::precision::{
    FromFloat, Mode, PrecisionPlan, ToFloat, cast_complex, cast_real, hold_as_pair,
    rebuild_from_pair,
};
#[cfg(feature = "parity")]
use super::plane::{dtype_of, err, no_overlap, shape_of};
#[cfg(feature = "parity")]
use num_complex::Complex;
#[cfg(feature = "parity")]
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
#[cfg(feature = "parity")]
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
#[cfg(feature = "parity")]
use pyo3::types::PyDict;

#[cfg(feature = "parity")]
const ALL: [DType; 11] = [
    DType::Bool,
    DType::U8,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

#[cfg(feature = "parity")]
fn plan_of(mode: &str, compute: Option<&str>) -> PyResult<PrecisionPlan> {
    let c = compute
        .map(|c| {
            ALL.iter()
                .copied()
                .find(|d| d.name() == c)
                .ok_or_else(|| PyValueError::new_err(format!("unknown dtype {c:?}")))
        })
        .transpose()?;
    PrecisionPlan::new(Mode::parse(mode).map_err(err)?, c).map_err(err)
}

/// Every answer the plan gives, per torch dtype, plus its provenance stamp.
#[pyfunction]
#[pyo3(signature = (mode, compute=None))]
#[cfg(feature = "parity")]
fn precision_table<'py>(
    py: Python<'py>,
    mode: &str,
    compute: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = plan_of(mode, compute)?;
    let d = PyDict::new(py);
    d.set_item("compute", p.compute.torch_name())?;
    d.set_item("compute_complex", p.compute_complex().torch_name())?;
    d.set_item("casts_down_at_entry", p.casts_down_at_entry())?;
    let prov = PyDict::new(py);
    for (k, v) in p.provenance() {
        prov.set_item(k, v)?;
    }
    d.set_item("provenance", prov)?;
    let per = PyDict::new(py);
    for dt in ALL {
        let row = PyDict::new(py);
        row.set_item("target", p.target(dt).torch_name())?;
        row.set_item("compute_dtype", p.compute_dtype(dt).torch_name())?;
        row.set_item("float_dtype", p.float_dtype(dt).torch_name())?;
        row.set_item("served", p.served(dt).torch_name())?;
        row.set_item("complex_dtype", p.complex_dtype(dt).torch_name())?;
        row.set_item("coordinate_dtype", p.coordinate_dtype(dt).torch_name())?;
        row.set_item(
            "as_float",
            p.as_float(dt)
                .map_or("TypeError".to_owned(), DType::torch_name),
        )?;
        per.set_item(dt.torch_name(), row)?;
    }
    d.set_item("dtypes", per)?;
    Ok(d)
}

#[cfg(feature = "parity")]
fn real_cast<S: ToFloat + Element, D: FromFloat + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let xr: PyReadonlyArrayDyn<'_, S> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, D> = out.extract()?;
    let (s, d) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| cast_real(s, d)).map_err(err)
}

#[cfg(feature = "parity")]
fn complex_cast<S: ToFloat, D: FromFloat>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<S>: Element,
    Complex<D>: Element,
{
    let xr: PyReadonlyArrayDyn<'_, Complex<S>> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<D>> = out.extract()?;
    let (s, d) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| cast_complex(s, d)).map_err(err)
}

#[cfg(feature = "parity")]
macro_rules! from_src {
    ($py:expr, $x:expr, $out:expr, $src:expr, $D:ty) => {
        for_dtype!($src, S => real_cast::<S, $D>($py, $x, $out), [U8, I16, U16, I32, F16, F32, F64],
            else Err(PyTypeError::new_err(format!(
                "cannot cast {} to a real float",
                $src.name()
            ))))
    };
}

/// `x.to(out.dtype)` as torch casts: real -> float16/32/64, complex -> complex64/128.
#[pyfunction]
#[cfg(feature = "parity")]
fn cast_into(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    no_overlap(py, x, out)?;
    if shape_of(x)? != shape_of(out)? {
        return Err(PyValueError::new_err("shape mismatch between x and out"));
    }
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (s, DType::F16) => from_src!(py, x, out, s, F16),
        (s, DType::F32) => from_src!(py, x, out, s, f32),
        (s, DType::F64) => from_src!(py, x, out, s, f64),
        (DType::C64, DType::C64) => complex_cast::<f32, f32>(py, x, out),
        (DType::C64, DType::C128) => complex_cast::<f32, f64>(py, x, out),
        (DType::C128, DType::C64) => complex_cast::<f64, f32>(py, x, out),
        (DType::C128, DType::C128) => complex_cast::<f64, f64>(py, x, out),
        (s, d) => Err(PyTypeError::new_err(format!(
            "cannot cast {} to {}",
            s.name(),
            d.name()
        ))),
    }
}

#[cfg(feature = "parity")]
fn hold_typed<S: ToFloat>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<S>: Element,
{
    let shape = shape_of(x)?;
    let xr: PyReadonlyArrayDyn<'_, Complex<S>> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, F16> = out.extract()?;
    let mut want = shape.clone();
    if let Some(c) = want.first_mut() {
        *c *= 2;
    }
    if shape_of(out)? != want {
        return Err(PyValueError::new_err(format!(
            "out must have shape {want:?}"
        )));
    }
    let (s, d) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| hold_as_pair(s, &shape, d))
        .map(|_| ())
        .map_err(err)
}

/// `device_lift.hold_as_pair(x)`: `(C, *S)` complex into a `(2C, *S)` float16 `out`.
#[pyfunction]
#[cfg(feature = "parity")]
fn hold_as_pair_into(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    no_overlap(py, x, out)?;
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (DType::C64, DType::F16) => hold_typed::<f32>(py, x, out),
        (DType::C128, DType::F16) => hold_typed::<f64>(py, x, out),
        (a, b) => Err(PyTypeError::new_err(format!(
            "hold_as_pair: {} -> {} (want complex -> float16)",
            a.name(),
            b.name()
        ))),
    }
}

#[cfg(feature = "parity")]
fn rebuild_typed<D: FromFloat>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<D>: Element,
{
    let shape = shape_of(x)?;
    let xr: PyReadonlyArrayDyn<'_, F16> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<D>> = out.extract()?;
    let mut want = shape.clone();
    if want.len() >= 3 {
        want[1] /= 2;
    }
    if shape_of(out)? != want {
        return Err(PyValueError::new_err(format!(
            "out must have shape {want:?}"
        )));
    }
    let (s, d) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| rebuild_from_pair(s, &shape, d))
        .map(|_| ())
        .map_err(err)
}

/// `device_lift.rebuild_from_pair(x, compute)`: `(B, 2C, *S)` float16 into a complex `out`.
#[pyfunction]
#[cfg(feature = "parity")]
fn rebuild_from_pair_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (DType::F16, DType::C64) => rebuild_typed::<f32>(py, x, out),
        (DType::F16, DType::C128) => rebuild_typed::<f64>(py, x, out),
        (a, b) => Err(PyTypeError::new_err(format!(
            "a held pair is a float16 tensor; got {} -> {}",
            a.name(),
            b.name()
        ))),
    }
}

/// The keys the items of one batch hold as pairs (`_paired_keys` over their markers).
#[pyfunction]
#[cfg(feature = "parity")]
fn paired_keys(markers: Vec<String>) -> PyResult<Vec<String>> {
    let refs: Vec<&str> = markers.iter().map(String::as_str).collect();
    precision::paired_keys(&refs).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PAIR_MARKER", precision::PAIR_MARKER)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(precision_table, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(cast_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(hold_as_pair_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(rebuild_from_pair_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(paired_keys, m)?)?;
    Ok(())
}
