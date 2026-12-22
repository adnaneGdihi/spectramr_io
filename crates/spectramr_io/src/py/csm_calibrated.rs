//! Bindings for the calibrated coil maps (`coils::calibrated`): the computed methods' names, the
//! host maps of one method into a caller-owned output, and the owner's last two steps (resize,
//! unit RSS) for maps that come from elsewhere (`method="file"`), the GIL released.
//! `spectramr_io.csm_calibrated` owns the dispatch and picks the backend from the device.

use super::super::coils::calibrated::{
    CalReal, Calibrated, LOG_CEILING, LOG_EPS, METHODS, Method, calibrated_threads, finish_threads,
};
use super::super::kernels::interp::bilinear::Lerp;
use super::super::kernels::math::elem::Elem;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn shape4(name: &str, s: &[usize]) -> PyResult<[usize; 4]> {
    s.try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must be (B, C, H, W), got {s:?}")))
}

/// The methods `csm_calibrated_into` computes, in table order.
#[pyfunction]
fn csm_calibrated_methods() -> Vec<&'static str> {
    METHODS.iter().map(|(n, _)| *n).collect()
}

type Io<'a, 'py> = (
    &'a Bound<'py, PyAny>,
    Option<&'a Bound<'py, PyAny>>,
    &'a Bound<'py, PyAny>,
);

fn run_t<T: CalReal + Element>(
    py: Python<'_>,
    (kspace, start, out): Io<'_, '_>,
    shape: [usize; 4],
    cal: Calibrated,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element + Elem<R = T>,
{
    let kr: PyReadonlyArrayDyn<'_, Complex<T>> = kspace.extract()?;
    let sr: Option<PyReadonlyArrayDyn<'_, Complex<T>>> = start.map(|s| s.extract()).transpose()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    let k = super::c_slice("kspace", &kr)?;
    let v = match &sr {
        Some(s) => super::c_slice("start", s)?,
        None => &[],
    };
    let o = super::c_slice_mut("maps", &mut ow)?;
    py.detach(|| calibrated_threads(k, shape, v, &cal, o, t))
        .map_err(err)
}

/// `estimate_smaps_calibrated(kspace, log_scaled=, method=, kernel_size=, acs_size=,
/// eigen_threshold=, eps=)` for a computed `method` into `out` (the k-space's shape and dtype);
/// `start` is `csm_power_start` of seed 0 for `power_iter` and is not read otherwise.
#[pyfunction]
#[pyo3(signature = (kspace, start, out, method, log_scaled, acs_size=(24, 24), kernel_size=6, eigen_threshold=0.95, eps=1e-8, threads=None))]
#[allow(clippy::too_many_arguments)]
fn csm_calibrated_into(
    py: Python<'_>,
    kspace: &Bound<'_, PyAny>,
    start: Option<&Bound<'_, PyAny>>,
    out: &Bound<'_, PyAny>,
    method: &str,
    log_scaled: bool,
    acs_size: (usize, usize),
    kernel_size: usize,
    eigen_threshold: f64,
    eps: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let method = Method::named(method).map_err(err)?;
    no_overlap(py, kspace, out)?;
    let shape = shape4("kspace", &shape_of(kspace)?)?;
    let [b, c, h, w] = shape;
    let dt = dtype_name("kspace", kspace)?;
    if shape_of(out)? != shape || dtype_name("out", out)? != dt {
        return Err(PyValueError::new_err(format!(
            "maps must be {shape:?} {dt}, got {:?} {}",
            shape_of(out)?,
            dtype_name("out", out)?
        )));
    }
    match (method, start) {
        (Method::PowerIter, None) => {
            return Err(PyValueError::new_err("power_iter needs its start vector"));
        }
        (Method::PowerIter, Some(s)) => {
            no_overlap(py, s, out)?;
            if shape_of(s)? != [b, h, w, c] || dtype_name("start", s)? != dt {
                return Err(PyValueError::new_err(format!(
                    "the start must be {:?} {dt}",
                    [b, h, w, c]
                )));
            }
        }
        _ => {}
    }
    let cal = Calibrated {
        method,
        acs: acs_size,
        log_scaled,
        kernel_size,
        eigen_threshold,
        eps,
    };
    let t = threads_of(threads)?;
    let io = (kspace, start, out);
    match dt.as_str() {
        "complex64" => run_t::<f32>(py, io, shape, cal, t),
        "complex128" => run_t::<f64>(py, io, shape, cal, t),
        other => Err(PyTypeError::new_err(format!(
            "calibrated maps take complex64 or complex128 k-space, got {other}"
        ))),
    }
}

fn finish_t<T: Lerp + Element>(
    py: Python<'_>,
    maps: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    (shape, hw): ([usize; 4], [usize; 2]),
    eps: f64,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element + Elem<R = T>,
{
    let mr: PyReadonlyArrayDyn<'_, Complex<T>> = maps.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    let m = super::c_slice("maps", &mr)?;
    let o = super::c_slice_mut("out", &mut ow)?;
    py.detach(|| finish_threads(m, shape, hw, eps, o, t))
        .map_err(err)
}

/// The owner's last two steps on complex `(B, C, H, W)` maps into `out` `(B, C, Ho, Wo)`: the
/// bilinear resize (`align_corners=False`, real and imaginary parts) when `(Ho, Wo) != (H, W)`,
/// then `maps / sqrt(sum_c |s_c|^2 + eps)`.
#[pyfunction]
#[pyo3(signature = (maps, out, eps=1e-8, threads=None))]
fn csm_finish_into(
    py: Python<'_>,
    maps: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    eps: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, maps, out)?;
    let shape = shape4("maps", &shape_of(maps)?)?;
    let o = shape4("out", &shape_of(out)?)?;
    let dt = dtype_name("maps", maps)?;
    if o[..2] != shape[..2] || dtype_name("out", out)? != dt {
        return Err(PyValueError::new_err(format!(
            "out must be ({}, {}, Ho, Wo) {dt}, got {o:?}",
            shape[0], shape[1]
        )));
    }
    let t = threads_of(threads)?;
    let geo = (shape, [o[2], o[3]]);
    match dt.as_str() {
        "complex64" => finish_t::<f32>(py, maps, out, geo, eps, t),
        "complex128" => finish_t::<f64>(py, maps, out, geo, eps, t),
        other => Err(PyTypeError::new_err(format!(
            "coil maps must be complex64 or complex128, got {other}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(csm_calibrated_methods, m)?)?;
    m.add_function(wrap_pyfunction!(csm_calibrated_into, m)?)?;
    m.add_function(wrap_pyfunction!(csm_finish_into, m)?)?;
    m.add("CSM_LOG_EPS", LOG_EPS)?;
    m.add("CSM_LOG_CEILING", LOG_CEILING)
}
