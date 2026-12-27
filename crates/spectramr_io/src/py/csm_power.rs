//! Binding of the power-iteration coil maps (`coils::power_iter`): the host maps into a
//! caller-owned output, the GIL released. `spectramr_io.csm` picks the backend from the tensor's
//! device; this is the CPU half.

use super::super::coils::power_iter::{PowerIter, power_iter_threads};
use super::super::kernels::fft::FftReal;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn shape4(name: &str, s: &[usize]) -> PyResult<[usize; 4]> {
    s.try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must be (B, C, H, W), got {s:?}")))
}

fn run_t<T: FftReal + Element>(
    py: Python<'_>,
    (kspace, out): (&Bound<'_, PyAny>, &Bound<'_, PyAny>),
    shape: [usize; 4],
    p: PowerIter,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let kr: PyReadonlyArrayDyn<'_, Complex<T>> = kspace.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    let k = super::c_slice("kspace", &kr)?;
    let o = super::c_slice_mut("maps", &mut ow)?;
    py.detach(|| power_iter_threads(k, shape, &p, o, t))
        .map_err(err)
}

/// The power-iteration maps of complex `kspace` `(B, C, H, W)` into `out` of that shape and dtype.
#[pyfunction]
#[pyo3(signature = (kspace, out, kernel_size=7, num_iter=10, threads=None))]
fn csm_power_iter_into(
    py: Python<'_>,
    kspace: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    kernel_size: usize,
    num_iter: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, kspace, out)?;
    let shape = shape4("kspace", &shape_of(kspace)?)?;
    if shape_of(out)? != shape {
        return Err(PyValueError::new_err(format!(
            "maps must be {shape:?}, got {:?}",
            shape_of(out)?
        )));
    }
    let dt = dtype_name("kspace", kspace)?;
    if dtype_name("out", out)? != dt {
        return Err(PyTypeError::new_err(format!(
            "kspace and maps must share one dtype, kspace is {dt}"
        )));
    }
    let p = PowerIter {
        kernel_size,
        num_iter,
    };
    let t = threads_of(threads)?;
    match dt.as_str() {
        "complex64" => run_t::<f32>(py, (kspace, out), shape, p, t),
        "complex128" => run_t::<f64>(py, (kspace, out), shape, p, t),
        other => Err(PyTypeError::new_err(format!(
            "power-iteration maps take complex64 or complex128 k-space, got {other}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(csm_power_iter_into, m)?)
}
