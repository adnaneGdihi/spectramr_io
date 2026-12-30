//! Bindings of `kernels/streamline.rs`, on arrays and on torch tensors of one CUDA device.
//! `spectramr_io.flow_trace` owns them.

use super::c_slice;
use super::plane::{err, threads_of};
use crate::kernels::streamline::{self, Faces};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// `rate` and `next` are `(cell, axis, side)`, `cell` the first cell of every streamline and `place`
/// `(axis, streamline)`, all flat; the result is the way of each.
#[pyfunction]
#[pyo3(signature = (rate, next, cell, place, most, threads=None))]
fn follow_streamlines<'py>(
    py: Python<'py>,
    rate: PyReadonlyArray1<'_, f64>,
    next: PyReadonlyArray1<'_, i64>,
    cell: PyReadonlyArray1<'_, i64>,
    place: PyReadonlyArray1<'_, f64>,
    most: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let t = threads_of(threads)?;
    let f = Faces {
        rate: c_slice("rate", &rate)?,
        next: c_slice("next", &next)?,
        most,
    };
    let (cell, place) = (c_slice("cell", &cell)?, c_slice("place", &place)?);
    let out = py
        .detach(|| streamline::follow(&f, cell, place, t))
        .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// The same on CUDA: `on` holds the four arrays on the device of `frame`, whose cells the caller vouches
/// for, and `out` takes the result.
#[cfg(feature = "cuda")]
#[pyfunction]
fn gpu_follow_streamlines(
    py: Python<'_>,
    frame: (i32, u64),
    on: [Bound<'_, PyAny>; 4],
    most: usize,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    use super::scanner_twin_cuda::ptr;
    use crate::backend::cuda::streamline::{Buffers, follow};

    let size = |t: &Bound<'_, PyAny>| t.call_method0("numel")?.extract::<usize>();
    let (faces, starts, device) = (size(&on[1])?, size(&on[2])?, frame.0);
    let b = Buffers {
        rate: ptr(&on[0], "rate", device, "float64", faces)?,
        next: ptr(&on[1], "next", device, "int64", faces)?,
        cell: ptr(&on[2], "cell", device, "int64", starts)?,
        place: ptr(&on[3], "place", device, "float64", 3 * starts)?,
        out: ptr(out, "out", device, "float64", starts)?,
    };
    py.detach(|| follow(frame, &b, starts, most)).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    m.add_function(wrap_pyfunction!(gpu_follow_streamlines, m)?)?;
    m.add_function(wrap_pyfunction!(follow_streamlines, m)?)
}
