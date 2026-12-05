//! `PlanePass`: one pass of the plane's loader over `core::scoped_par::Ordered`. Worker threads
//! (not processes) claim jobs in index order; each job takes the GIL only to call the Python
//! `fetch(job)` (subject load, transforms, collate), whose kernels release it again. Batches come
//! back in job order, and the consumer waits with the GIL released.
//!
//! A job's exception ends the pass after every earlier batch; it is raised once, unchanged. The
//! pass shuts down (joining its threads with the GIL released) when it ends, on `close()` and when
//! it is collected. A process forked while a pass runs inherits none of its threads: `__next__`
//! in the child raises instead of waiting forever, and closing it there leaks the parent's pool
//! instead of joining threads that do not exist. Peak memory: `window` batches in flight.
//! Also here: the collate's byte stack (`kernels::math::stack`) and the shuffle permutation.

use super::super::super::core::error::Error;
use super::super::super::core::scoped_par::{Ordered, Panicked};
use super::super::super::rng::Stream;
use super::super::math::{StackError, stack_bytes};
use super::super::plane::{err, threads_of};
use super::tensor::{alloc as new_tensor, readable, view};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

impl From<Panicked> for PyErr {
    fn from(p: Panicked) -> PyErr {
        PyRuntimeError::new_err(format!("a loader worker thread panicked: {}", p.0))
    }
}

type Pool = Ordered<Py<PyAny>, PyErr>;

#[pyclass(name = "PlanePass", module = "spectramr_native", weakref)]
pub struct PlanePass {
    pool: Option<Pool>,
    jobs: usize,
}

fn shut(py: Python<'_>, pool: Option<Pool>) {
    match pool {
        // A forked child has none of the threads to join; its copy of the pool is leaked.
        Some(p) if p.pid() != std::process::id() => std::mem::forget(p),
        Some(mut p) => py.detach(move || p.shutdown()),
        None => {}
    }
}

#[pymethods]
impl PlanePass {
    /// `fetch(job)` for `job in 0..jobs` on `workers` threads (0: on the caller's thread), at most
    /// `window` batches ahead of the consumer.
    #[new]
    fn new(fetch: Py<PyAny>, jobs: usize, workers: usize, window: usize) -> PyResult<Self> {
        let fetch = Arc::new(fetch);
        Self::of(jobs, workers, window, move |k| {
            Python::attach(|py| fetch.call1(py, (k,)))
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __len__(&self) -> usize {
        self.jobs
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(pool) = self.pool.as_mut() else {
            return Ok(None);
        };
        if pool.pid() != std::process::id() {
            return Err(PyRuntimeError::new_err(format!(
                "this loader pass was started in process {}; a forked process has none of its \
                 worker threads. Start a new pass (iter(loader)) in this process",
                pool.pid()
            )));
        }
        // An inline job runs here; it takes the GIL itself where it runs Python.
        let next = py.detach(|| pool.recv());
        match next {
            Some(Ok(batch)) => Ok(Some(batch)),
            other => {
                shut(py, self.pool.take());
                other.transpose()
            }
        }
    }

    /// A live pass holds threads; like torch's loader iterators it cannot be pickled.
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyNotImplementedError::new_err(
            "a PlanePass (a running loader pass) cannot be pickled",
        ))
    }

    /// End the pass: no new job starts, running jobs finish, the threads are joined.
    fn close(&mut self, py: Python<'_>) {
        shut(py, self.pool.take());
    }
}

impl PlanePass {
    /// A pass running `job(k)` for `k in 0..jobs` (see `new`).
    pub fn of(
        jobs: usize,
        workers: usize,
        window: usize,
        job: impl Fn(usize) -> PyResult<Py<PyAny>> + Send + Sync + 'static,
    ) -> PyResult<Self> {
        let pool = Ordered::new(jobs, workers, window, job)
            .map_err(|e| PyRuntimeError::new_err(format!("cannot start a loader thread: {e}")))?;
        Ok(Self {
            pool: Some(pool),
            jobs,
        })
    }
}

impl Drop for PlanePass {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.take() {
            Python::attach(|py| shut(py, Some(pool)));
        }
    }
}

/// Permutation `0..n` of the stream keyed by `seed` (Fisher–Yates, `rng::Stream`).
#[pyfunction]
fn plane_permutation(seed: u64, n: usize) -> PyResult<Vec<u64>> {
    let mut out = vec![0u64; n];
    Stream::from_seed(seed)
        .permutation_into(0, &mut out)
        .map_err(err)?;
    Ok(out)
}

/// `torch.stack(tensors)` into a new tensor, any dtype, with the GIL released: a thin entry
/// over `py::math::stack_bytes`, the body `stack_into` runs too.
#[pyfunction]
pub fn plane_stack<'py>(tensors: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let first = tensors
        .first()
        .ok_or_else(|| PyValueError::new_err("stack expects a non-empty list of tensors"))?;
    let py = first.py();
    let dtype = first.getattr("dtype")?;
    let held = tensors
        .iter()
        .map(|t| readable(t, "a batch tensor"))
        .collect::<PyResult<Vec<_>>>()?;
    let views = held.iter().map(view).collect::<PyResult<Vec<_>>>()?;
    for (k, t) in held.iter().enumerate() {
        if !t.getattr("dtype")?.eq(&dtype)? {
            return Err(PyRuntimeError::new_err(format!(
                "stack expects each tensor to have the same dtype, but got {dtype} at entry 0 and \
                 {} at entry {k}",
                t.getattr("dtype")?
            )));
        }
    }
    let shapes: Vec<Vec<usize>> = views.iter().map(|v| v.shape.clone()).collect();
    // SAFETY: every tensor in `held` is alive for the whole call.
    let items: Vec<&[u8]> = views.iter().map(|v| unsafe { v.bytes() }).collect();
    stack_new(py, &dtype, &shapes, &items)
}

/// `items` (C-contiguous, of `shapes`) stacked into a new tensor of `dtype` with the GIL
/// released, with `torch.stack`'s size message.
pub fn stack_new<'py>(
    py: Python<'py>,
    dtype: &Bound<'py, PyAny>,
    shapes: &[Vec<usize>],
    items: &[&[u8]],
) -> PyResult<Bound<'py, PyAny>> {
    let mut shape = vec![items.len()];
    shape.extend_from_slice(&shapes[0]);
    let t = threads_of(None)?;
    new_tensor(py, dtype, &shape, |dst| {
        stack_bytes(shapes, items, &shape, dst, t).map_err(|e| match e {
            StackError::Entry(k) => Error::Runtime(format!(
                "stack expects each tensor to be equal size, but got {:?} at entry 0 and {:?} at \
                 entry {k}",
                shapes[0], shapes[k]
            )),
            StackError::Out(want) => Error::Runtime(format!("stacked shape {want:?}")),
            StackError::Kernel(e) => e,
        })
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlanePass>()?;
    m.add_function(wrap_pyfunction!(plane_permutation, m)?)?;
    m.add_function(wrap_pyfunction!(plane_stack, m)?)
}
