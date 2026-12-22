//! One reduction of the solver spaces on its own (`--features parity`), so its CPU and CUDA forms
//! are compared directly and not through a solve.

use super::c_slice;
use super::plane::err;
use crate::core::error::{Error, Result};
use crate::solvers::space::{Coils, Grid, Lead, Norm, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};
use num_complex::Complex;
use numpy::PyReadonlyArrayDyn;
use pyo3::prelude::*;

/// `(items, sets, coils, h, w)`; the vectors of `power` are maps of that shape, those of the others
/// have any length of whole items.
type Dims = (usize, usize, usize, usize, usize);

fn reduce<S: Space>(s: &S, kind: &str, v: &[S::Vector], d: Dims, out: &S::Scalars) -> Result<()> {
    let (items, sets, coils, h, w) = d;
    let corner = (h / 4, w / 4);
    match (kind, v) {
        ("dot", [x, y]) => s.dot(x, y, out),
        ("diff", [a, b, c, d]) => s.dot_diff((a, b), (c, d), out),
        ("one", [x]) => s.measure(Norm::One, (h, w), corner, x, out),
        ("peak", [x]) => s.measure(Norm::Peak, (h, w), corner, x, out),
        ("power", [m]) => {
            let grid = Grid {
                items,
                frames: 1,
                h,
                w,
            };
            let maps = Lead { items, frames: 1 };
            let c = Coils {
                grid,
                sets,
                coils,
                maps,
            };
            s.map_power(&c, m, out)
        }
        _ => Err(Error::Value(format!(
            "no reduction {kind:?} of {} vectors",
            v.len()
        ))),
    }
}

/// The reduction `kind` of `vectors` per item on the host.
#[pyfunction]
fn solver_reduce(
    kind: &str,
    vectors: Vec<PyReadonlyArrayDyn<'_, Complex<f32>>>,
    dims: Dims,
    threads: usize,
) -> PyResult<Vec<f64>> {
    let v = (vectors.iter())
        .map(|a| c_slice("vector", a).map(CpuVector::In))
        .collect::<PyResult<Vec<_>>>()?;
    let s = CpuSpace::new(dims.0, threads);
    let out = s.scalars(0.0).map_err(err)?;
    reduce(&s, kind, &v, dims, &out).map_err(err)?;
    Ok(out.get())
}

/// The same on CUDA into the float64 tensor at `out`, for vectors at `(address, elements)`.
/// Without a workspace `(address, bytes)` it only returns the bytes one needs.
#[cfg(feature = "cuda")]
#[pyfunction]
#[pyo3(signature = (frame, kind, vectors, dims, out, work=None))]
fn gpu_solver_reduce(
    frame: (i32, u64),
    kind: &str,
    vectors: Vec<(u64, usize)>,
    dims: Dims,
    out: u64,
    work: Option<(u64, usize)>,
) -> PyResult<usize> {
    use crate::backend::cuda::solvers::{CudaSpace, DevScalars, DevVector};
    let v: Vec<_> = (vectors.iter())
        .map(|&(p, n)| DevVector::at(p, n))
        .collect();
    let out = DevScalars::at(out);
    let s = CudaSpace::measuring(frame.0, dims.0);
    reduce(&s, kind, &v, dims, &out).map_err(err)?;
    let need = s.need();
    if let Some(work) = work {
        let s = CudaSpace::running(frame, dims.0, need, work).map_err(err)?;
        reduce(&s, kind, &v, dims, &out).map_err(err)?;
    }
    Ok(need.bytes())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solver_reduce, m)?)?;
    #[cfg(feature = "cuda")]
    m.add_function(wrap_pyfunction!(gpu_solver_reduce, m)?)?;
    Ok(())
}
