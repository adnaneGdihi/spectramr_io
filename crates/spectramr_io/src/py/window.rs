//! Host bindings of the sliding-window halves (`kernels::window`): the plan, the patch gather,
//! the window weight and the overlap-add. Inputs are borrowed C-contiguous numpy arrays (torch
//! CPU tensors through `.numpy()`), outputs are the caller's; every kernel runs with the GIL
//! released. `spectramr_io.window` owns the tensors and dispatches on their device.

use super::super::core::dtype::DType;
use super::super::core::half::F16;
use super::super::kernels::window::extract::extract_bytes;
use super::super::kernels::window::stitch::{Accum, Norm, accumulate, finish};
use super::super::kernels::window::{Blend, Plan, norm_name, pair};
use super::plane::{dtype_of, err, threads_of};
use super::{c_slice, c_slice_mut};
use num_complex::Complex;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The owner's window placement of `roi` over a `size` volume at `overlap`.
#[pyfunction]
fn window_plan<'py>(
    py: Python<'py>,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p = Plan::new(&size, &roi, overlap).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("size", p.size.to_vec())?;
    d.set_item("roi", p.roi.to_vec())?;
    d.set_item("stride", p.stride.to_vec())?;
    d.set_item("padded", p.padded.to_vec())?;
    d.set_item("counts", p.counts.to_vec())?;
    d.set_item("edge", p.edge.name())?;
    d.set_item("windows", p.windows())?;
    Ok(d)
}

/// Windows `first .. first + count` of the `(B, C, *size)` volume `x` (its bytes, `itemsize` per
/// element) into `out` (the bytes of `(count * B, C, *roi)`).
#[pyfunction]
#[pyo3(signature = (x, out, itemsize, batch, channels, size, roi, overlap, first, count, threads=None))]
#[allow(clippy::too_many_arguments)]
fn window_extract_into(
    py: Python<'_>,
    x: PyReadonlyArrayDyn<'_, u8>,
    mut out: PyReadwriteArrayDyn<'_, u8>,
    itemsize: usize,
    batch: usize,
    channels: usize,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
    first: usize,
    count: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let plan = Plan::new(&size, &roi, overlap).map_err(err)?;
    let t = threads_of(threads)?;
    let (s, d) = (c_slice("x", &x)?, c_slice_mut("out", &mut out)?);
    let bc = [batch, channels];
    py.detach(|| extract_bytes(&plan, s, itemsize, bc, (first, count), d, t))
        .map_err(err)
}

/// The float32 window weight of `roi` under `mode` (`"gaussian"` or `"constant"`) into `out`.
#[pyfunction]
fn window_weight_into(
    mut out: PyReadwriteArrayDyn<'_, f32>,
    roi: Vec<usize>,
    mode: &str,
) -> PyResult<()> {
    let blend = Blend::parse(mode).map_err(err)?;
    let plan = Plan::new(&roi, &roi, 0.0).map_err(err)?;
    let d = c_slice_mut("out", &mut out)?;
    if d.len() != plan.window_voxels() {
        return Err(PyValueError::new_err(format!(
            "out has {} values, the window {}",
            d.len(),
            plan.window_voxels()
        )));
    }
    d.copy_from_slice(&plan.weight(blend));
    Ok(())
}

struct Chunk {
    plan: Plan,
    bc: [usize; 2],
    range: (usize, usize),
    threads: usize,
}

fn acc_typed<A: Element + Accum<P>, P: Element + Copy + Send + Sync>(
    py: Python<'_>,
    acc: &Bound<'_, PyAny>,
    pred: &Bound<'_, PyAny>,
    weight: &[f32],
    k: &Chunk,
) -> PyResult<()> {
    let mut aw: PyReadwriteArrayDyn<'_, A> = acc.extract()?;
    let pr: PyReadonlyArrayDyn<'_, P> = pred.extract()?;
    let (a, p) = (c_slice_mut("acc", &mut aw)?, c_slice("pred", &pr)?);
    py.detach(|| accumulate(&k.plan, a, p, weight, k.bc, k.range, k.threads))
        .map_err(err)
}

/// Blend `pred` (`(count * B, C, *roi)`) of windows `first .. first + count` into `acc`
/// (`(B, C, *size)`) with the float32 `weight`; the dtype pair is one of `kernels::window::PAIRS`.
#[pyfunction]
#[pyo3(signature = (acc, pred, weight, batch, channels, size, roi, overlap, first, count, threads=None))]
#[allow(clippy::too_many_arguments)]
fn window_accumulate_into(
    py: Python<'_>,
    acc: &Bound<'_, PyAny>,
    pred: &Bound<'_, PyAny>,
    weight: PyReadonlyArrayDyn<'_, f32>,
    batch: usize,
    channels: usize,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
    first: usize,
    count: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let k = Chunk {
        plan: Plan::new(&size, &roi, overlap).map_err(err)?,
        bc: [batch, channels],
        range: (first, count),
        threads: threads_of(threads)?,
    };
    let w = c_slice("weight", &weight)?;
    let (da, dp) = (dtype_of(py, "acc", acc)?, dtype_of(py, "pred", pred)?);
    match pair(da, dp).map_err(err)? {
        "f32_f32" => acc_typed::<f32, f32>(py, acc, pred, w, &k),
        "f64_f64" => acc_typed::<f64, f64>(py, acc, pred, w, &k),
        "f32_f64" => acc_typed::<f32, f64>(py, acc, pred, w, &k),
        "c64_c64" => acc_typed::<Complex<f32>, Complex<f32>>(py, acc, pred, w, &k),
        "c128_c128" => acc_typed::<Complex<f64>, Complex<f64>>(py, acc, pred, w, &k),
        "f16_f16" => acc_typed::<F16, F16>(py, acc, pred, w, &k),
        "f32_f16" => acc_typed::<f32, F16>(py, acc, pred, w, &k),
        other => Err(PyTypeError::new_err(format!(
            "no host body for the pair {other}"
        ))),
    }
}

fn fin_typed<A: Element + Norm>(
    py: Python<'_>,
    acc: &Bound<'_, PyAny>,
    weight: &[f32],
    plan: &Plan,
    threads: usize,
) -> PyResult<()> {
    let mut aw: PyReadwriteArrayDyn<'_, A> = acc.extract()?;
    let a = c_slice_mut("acc", &mut aw)?;
    py.detach(|| finish(plan, a, weight, threads)).map_err(err)
}

/// `acc /= max(count, 1e-8)` in place, the count summed from `weight` over every window.
#[pyfunction]
#[pyo3(signature = (acc, weight, size, roi, overlap, threads=None))]
fn window_finish_into(
    py: Python<'_>,
    acc: &Bound<'_, PyAny>,
    weight: PyReadonlyArrayDyn<'_, f32>,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let plan = Plan::new(&size, &roi, overlap).map_err(err)?;
    let t = threads_of(threads)?;
    let w = c_slice("weight", &weight)?;
    let da: DType = dtype_of(py, "acc", acc)?;
    match norm_name(da).map_err(err)? {
        "f32" => fin_typed::<f32>(py, acc, w, &plan, t),
        "f64" => fin_typed::<f64>(py, acc, w, &plan, t),
        "c64" => fin_typed::<Complex<f32>>(py, acc, w, &plan, t),
        "c128" => fin_typed::<Complex<f64>>(py, acc, w, &plan, t),
        other => Err(PyTypeError::new_err(format!(
            "no host normalisation for {other}"
        ))),
    }
}

/// Raise `TypeError` unless torch dtypes `acc` and `pred` (`"torch.float32"`) are one of
/// `kernels::window::PAIRS`; the check both backends' callers run before touching the tensors.
#[pyfunction]
fn window_check_pair(acc: &str, pred: &str) -> PyResult<()> {
    let of = |n: &str| {
        DType::from_torch_name(n)
            .ok_or_else(|| PyTypeError::new_err(format!("{n} is not a dtype the windows know")))
    };
    pair(of(acc)?, of(pred)?).map(|_| ()).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(window_plan, m)?)?;
    m.add_function(wrap_pyfunction!(window_check_pair, m)?)?;
    m.add_function(wrap_pyfunction!(window_extract_into, m)?)?;
    m.add_function(wrap_pyfunction!(window_weight_into, m)?)?;
    m.add_function(wrap_pyfunction!(window_accumulate_into, m)?)?;
    m.add_function(wrap_pyfunction!(window_finish_into, m)?)
}
