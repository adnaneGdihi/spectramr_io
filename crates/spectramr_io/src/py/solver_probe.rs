//! One reduction, or the normal operator, of the solver spaces on its own (`--features parity`), so
//! its CPU and CUDA forms are compared directly and not through a solve.

use super::c_slice;
use super::plane::err;
use crate::core::error::{Error, Result};
use crate::solvers::space::{Coils, Grid, Lead, Norm, Space, apart};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};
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

/// `S^H F^H w F S x` into `out`, fused or by its parts; `w` holds a centred plane per item.
fn normal<S: Space>(
    s: &S,
    fused: bool,
    (items, sets, coils, h, w): Dims,
    (maps, weights, x): (&S::Vector, &S::Weights, &S::Vector),
    out: &mut S::Vector,
) -> Result<()> {
    let maps_of = Lead { items, frames: 1 };
    let grid = Grid {
        items,
        frames: 1,
        h,
        w,
    };
    let c = Coils {
        grid,
        sets,
        coils,
        maps: maps_of,
    };
    let p = s.dft_order((weights, maps_of), (h, w), false)?;
    let mut y = s.vector(c.data())?;
    let args = (&c, Some(maps), (&p, maps_of), x);
    if fused {
        s.gram(args.0, args.1, args.2, args.3, (&mut y, out))
    } else {
        apart(s, args.0, args.1, args.2, args.3, (&mut y, out))
    }
}

#[pyfunction]
fn solver_normal<'py>(
    py: Python<'py>,
    fused: bool,
    dims: Dims,
    maps: PyReadonlyArrayDyn<'_, Complex<f32>>,
    weights: PyReadonlyArrayDyn<'_, f32>,
    x: PyReadonlyArrayDyn<'_, Complex<f32>>,
    threads: usize,
) -> PyResult<Bound<'py, numpy::PyArray1<Complex<f32>>>> {
    let s = CpuSpace::new(dims.0, threads);
    let (m, x) = (CpuVector::In(c_slice("maps", &maps)?), c_slice("x", &x)?);
    let w = CpuWeights::In(c_slice("weights", &weights)?);
    let mut out = s.vector(x.len() / dims.0).map_err(err)?;
    normal(&s, fused, dims, (&m, &w, &CpuVector::In(x)), &mut out).map_err(err)?;
    Ok(numpy::PyArray1::from_slice(py, out.get()))
}

/// The same on CUDA; `at` are the addresses of maps, weights, `x` and the output.
#[cfg(feature = "cuda")]
#[pyfunction]
#[pyo3(signature = (frame, fused, dims, at, work=None))]
fn gpu_solver_normal(
    frame: (i32, u64),
    fused: bool,
    dims: Dims,
    at: [u64; 4],
    work: Option<(u64, usize)>,
) -> PyResult<usize> {
    use crate::backend::cuda::solvers::{CudaSpace, DevVector, DevWeights};
    let (items, sets, coils, h, w) = dims;
    let n = items * sets * h * w;
    let (m, x) = (DevVector::at(at[0], n * coils), DevVector::at(at[2], n));
    let (weights, mut out) = (
        DevWeights::at(at[1], items * h * w),
        DevVector::at(at[3], n),
    );
    let s = CudaSpace::measuring(frame.0, items);
    normal(&s, fused, dims, (&m, &weights, &x), &mut out).map_err(err)?;
    let need = s.need();
    if let Some(work) = work {
        let s = CudaSpace::running(frame, items, need, work).map_err(err)?;
        normal(&s, fused, dims, (&m, &weights, &x), &mut out).map_err(err)?;
    }
    Ok(need.bytes())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solver_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(solver_normal, m)?)?;
    #[cfg(feature = "cuda")]
    {
        m.add_function(wrap_pyfunction!(gpu_solver_reduce, m)?)?;
        m.add_function(wrap_pyfunction!(gpu_solver_normal, m)?)?;
    }
    Ok(())
}
