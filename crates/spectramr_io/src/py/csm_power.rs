//! Bindings for the power-iteration coil maps (`coils::power_iter`): the owner's seeded start and
//! the host maps into a caller-owned output, the GIL released. `spectramr_io.csm` picks the
//! backend from the tensor's device; these are the CPU half.

use super::super::coils::power_iter::{PowerIter, power_iter_threads, start};
use super::super::kernels::fft::FftReal;
use super::super::rng::torch_normal::TorchRandn;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{Element, PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn shape4(name: &str, s: &[usize]) -> PyResult<[usize; 4]> {
    s.try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must be (B, C, H, W), got {s:?}")))
}

fn start_t<'py, T: TorchRandn + FftReal + Element>(
    py: Python<'py>,
    seed: u64,
    shape: [usize; 4],
) -> PyResult<Bound<'py, PyAny>>
where
    Complex<T>: Element,
{
    let v = py.detach(|| start::<T>(seed, shape)).map_err(err)?;
    let [b, c, h, w] = shape;
    Ok(PyArray1::from_vec(py, v).reshape([b, h, w, c])?.into_any())
}

/// The owner's normalised start for `(B, C, H, W)` k-space of `dtype`, laid out `(B, H, W, C)`:
/// `torch.randn((B, 1, H, W, C), dtype, generator=Generator().manual_seed(seed))` divided by its
/// per-pixel coil norm plus 1e-8.
#[pyfunction]
#[pyo3(signature = (seed, shape, dtype="complex64"))]
fn csm_power_start<'py>(
    py: Python<'py>,
    seed: u64,
    shape: [usize; 4],
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    match dtype {
        "complex64" => start_t::<f32>(py, seed, shape),
        "complex128" => start_t::<f64>(py, seed, shape),
        other => Err(PyTypeError::new_err(format!(
            "the start is complex64 or complex128, got {other}"
        ))),
    }
}

fn run_t<T: FftReal + Element>(
    py: Python<'_>,
    (kspace, v0, out): (&Bound<'_, PyAny>, &Bound<'_, PyAny>, &Bound<'_, PyAny>),
    shape: [usize; 4],
    p: PowerIter,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let kr: PyReadonlyArrayDyn<'_, Complex<T>> = kspace.extract()?;
    let sr: PyReadonlyArrayDyn<'_, Complex<T>> = v0.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    let (k, v) = (
        super::c_slice("kspace", &kr)?,
        super::c_slice("start", &sr)?,
    );
    let o = super::c_slice_mut("maps", &mut ow)?;
    py.detach(|| power_iter_threads(k, shape, v, &p, o, t))
        .map_err(err)
}

/// `estimate_csm_power_iter(kspace, C, kernel_size, num_iter, seed)` for complex `kspace`
/// `(B, C, H, W)` into `out` of that shape and dtype, from `start` (`csm_power_start` of the seed).
#[pyfunction]
#[pyo3(signature = (kspace, start, out, kernel_size=7, num_iter=10, threads=None))]
fn csm_power_iter_into(
    py: Python<'_>,
    kspace: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    kernel_size: usize,
    num_iter: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, kspace, out)?;
    no_overlap(py, start, out)?;
    let shape = shape4("kspace", &shape_of(kspace)?)?;
    let [b, c, h, w] = shape;
    if shape_of(out)? != shape || shape_of(start)? != [b, h, w, c] {
        return Err(PyValueError::new_err(format!(
            "maps must be {shape:?} and the start {:?}, got {:?} and {:?}",
            [b, h, w, c],
            shape_of(out)?,
            shape_of(start)?
        )));
    }
    let dt = dtype_name("kspace", kspace)?;
    if dtype_name("start", start)? != dt || dtype_name("out", out)? != dt {
        return Err(PyTypeError::new_err(format!(
            "kspace, start and maps must share one dtype, kspace is {dt}"
        )));
    }
    let p = PowerIter {
        kernel_size,
        num_iter,
    };
    let t = threads_of(threads)?;
    match dt.as_str() {
        "complex64" => run_t::<f32>(py, (kspace, start, out), shape, p, t),
        "complex128" => run_t::<f64>(py, (kspace, start, out), shape, p, t),
        other => Err(PyTypeError::new_err(format!(
            "power-iteration maps take complex64 or complex128 k-space, got {other}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(csm_power_start, m)?)?;
    m.add_function(wrap_pyfunction!(csm_power_iter_into, m)?)
}
