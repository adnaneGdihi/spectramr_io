//! Bindings of `kernels/parcels.rs`, on arrays and on torch tensors of one CUDA device.
//! `spectramr_io.balanced_history` owns them.

use super::c_slice;
use super::plane::{err, threads_of};
use crate::kernels::parcels::{self, Scan};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// `sizes` are the levels, the bins and the rows of the result; `slab` the low end of the slice and the
/// thickness of a bin, then the turns per height at the pulse before and at the pulse. The arrays are flat; the result is `(kind, wanted, group, 4)`, flat.
#[pyfunction]
#[pyo3(signature = (kinds, table, train, groups, due, sizes, slab, periodic, threads=None))]
#[allow(clippy::too_many_arguments)]
fn follow_parcels<'py>(
    py: Python<'py>,
    kinds: PyReadonlyArray1<'_, f64>,
    table: PyReadonlyArray1<'_, f32>,
    train: PyReadonlyArray1<'_, f32>,
    groups: PyReadonlyArray1<'_, f32>,
    due: PyReadonlyArray1<'_, i32>,
    sizes: [usize; 3],
    slab: [f32; 4],
    periodic: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let t = threads_of(threads)?;
    let s = Scan {
        kinds: c_slice("kinds", &kinds)?,
        table: c_slice("table", &table)?,
        train: c_slice("train", &train)?,
        groups: c_slice("groups", &groups)?,
        due: c_slice("due", &due)?,
        levels: sizes[0],
        bins: sizes[1],
        wanted: sizes[2],
        periodic,
        low: slab[0],
        width: slab[1],
        spoil: [slab[2], slab[3]],
    };
    let out = py.detach(|| parcels::follow(&s, t)).map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// The same on CUDA: the arrays of the host are checked, `on` holds them on `device`, and `out` takes the result.
#[cfg(feature = "cuda")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_follow_parcels(
    py: Python<'_>,
    frame: (i32, u64),
    kinds: PyReadonlyArray1<'_, f64>,
    table: PyReadonlyArray1<'_, f32>,
    train: PyReadonlyArray1<'_, f32>,
    groups: PyReadonlyArray1<'_, f32>,
    due: PyReadonlyArray1<'_, i32>,
    sizes: [usize; 3],
    slab: [f32; 4],
    periodic: bool,
    on: [Bound<'_, PyAny>; 5],
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    use super::scanner_twin_cuda::ptr;
    use crate::backend::cuda::parcels::{Buffers, follow};

    let s = Scan {
        kinds: c_slice("kinds", &kinds)?,
        table: c_slice("table", &table)?,
        train: c_slice("train", &train)?,
        groups: c_slice("groups", &groups)?,
        due: c_slice("due", &due)?,
        levels: sizes[0],
        bins: sizes[1],
        wanted: sizes[2],
        periodic,
        low: slab[0],
        width: slab[1],
        spoil: [slab[2], slab[3]],
    };
    let device = frame.0;
    let b = Buffers {
        kinds: ptr(&on[0], "kinds", device, "float64", s.kinds.len())?,
        table: ptr(&on[1], "table", device, "float32", s.table.len())?,
        train: ptr(&on[2], "train", device, "float32", s.train.len())?,
        groups: ptr(&on[3], "groups", device, "float32", s.groups.len())?,
        due: ptr(&on[4], "due", device, "int32", s.due.len())?,
        out: ptr(out, "out", device, "float32", s.size())?,
    };
    py.detach(|| follow(frame, &s, &b)).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    m.add_function(wrap_pyfunction!(gpu_follow_parcels, m)?)?;
    m.add_function(wrap_pyfunction!(follow_parcels, m)?)
}
