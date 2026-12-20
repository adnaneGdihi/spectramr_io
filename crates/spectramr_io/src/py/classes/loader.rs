//! `PlanePass`: the binding of one loader pass (`batch::run::Pass`), built only by
//! `plane_item_pass`. Worker threads (not processes) claim jobs in index order; each job is one
//! batch of the item path, which takes the GIL where it runs Python. Batches come back in job
//! order, and the consumer waits with the GIL released.
//!
//! A job's exception ends the pass after every earlier batch; it is raised once, unchanged. The
//! pass shuts down (joining its threads with the GIL released) when it ends, on `close()` and when
//! it is collected. A process forked while a pass runs inherits none of its threads: `__next__`
//! in the child raises instead of waiting forever, and closing it there leaks the parent's pool
//! instead of joining threads that do not exist. Peak memory: `window` batches in flight.
//! Also here: the collate's byte stack (`kernels::math::stack`), the shuffle permutation and a
//! data-parallel rank's share of it (`batch::shard`).

use super::super::super::batch::run::Pass;
use super::super::super::batch::shard::Shard;
use super::super::super::core::scoped_par::Panicked;
use super::super::super::kernels::math::stack::stack_threads;
use super::super::super::kernels::math::stack::{Stacked, stackable};
use super::super::super::rng::Stream;
use super::super::plane::{err, threads_of};
use super::applied::Applied;
use super::slab::Dest;
use super::tensor::alloc_empty;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError};
use pyo3::prelude::*;
use std::sync::Arc;

impl From<Panicked> for PyErr {
    fn from(p: Panicked) -> PyErr {
        PyRuntimeError::new_err(format!("a loader worker thread panicked: {}", p.0))
    }
}

type Pool = Pass<Py<PyAny>, PyErr>;

#[pyclass(name = "PlanePass", module = "spectramr_io", weakref)]
pub struct PlanePass {
    pool: Option<Pool>,
    jobs: usize,
    /// The CPUs the pass's worker threads are bound to (`affinity`), None: unbound.
    #[pyo3(get)]
    pub(super) cpus: Option<Vec<usize>>,
    timeout: Option<std::time::Duration>,
    /// What the pass's batches needed and how they were placed (`applied`).
    pub(super) applied: Arc<Applied>,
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
        let timeout = self.timeout;
        let next = py.detach(|| pool.recv_within(timeout));
        match next {
            Ok(Some(Ok(batch))) => Ok(Some(batch)),
            Ok(other) => {
                shut(py, self.pool.take());
                other.transpose()
            }
            Err(_stalled) => {
                if let Some(mut p) = self.pool.take() {
                    p.abandon();
                }
                Err(PyRuntimeError::new_err(format!(
                    "no batch arrived within the loader timeout of {:.1} s \
                     (data.loader.worker_timeout_s); the pass is abandoned and its threads \
                     are left to finish",
                    timeout.map_or(0.0, |t| t.as_secs_f64())
                )))
            }
        }
    }

    /// Wait at most `seconds` for each batch from the worker threads (0: forever).
    fn set_timeout(&mut self, seconds: f64) -> PyResult<()> {
        if !(seconds >= 0.0 && seconds.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "loader timeout {seconds}: must be a finite number of seconds >= 0"
            )));
        }
        self.timeout = (seconds > 0.0).then(|| std::time::Duration::from_secs_f64(seconds));
        Ok(())
    }

    /// A live pass holds threads; like torch's loader iterators it cannot be pickled.
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyNotImplementedError::new_err(
            "a PlanePass (a running loader pass) cannot be pickled",
        ))
    }

    /// The largest slab a batch of this pass has needed so far: the sum of its aligned views
    /// (a diagnostic high-water mark; 0 when no batch used a slab).
    #[getter]
    fn slab_bytes(&self) -> usize {
        self.applied.slab_bytes()
    }

    /// How the batches so far were placed: "native_slab", "out_slots", "pin_batch" or "pageable".
    #[getter]
    fn applied_mode(&self) -> &'static str {
        self.applied.mode()
    }

    /// End the pass: no new job starts, running jobs finish, the threads are joined.
    fn close(&mut self, py: Python<'_>) {
        shut(py, self.pool.take());
    }
}

impl PlanePass {
    /// A pass running `job(k)` for `k in 0..jobs` on `workers` threads (0: on the caller's
    /// thread), at most `window` batches ahead of the consumer.
    pub fn of(
        jobs: usize,
        workers: usize,
        window: usize,
        job: impl Fn(usize) -> PyResult<Py<PyAny>> + Send + Sync + 'static,
    ) -> PyResult<Self> {
        let pool = Pass::start(jobs, workers, window, job)
            .map_err(|e| PyRuntimeError::new_err(format!("cannot start a loader thread: {e}")))?;
        Ok(Self {
            pool: Some(pool),
            jobs,
            cpus: None,
            timeout: None,
            applied: Arc::default(),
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
    Stream::from_owner_seed(seed)
        .permutation_into(0, &mut out)
        .map_err(err)?;
    Ok(out)
}

/// Rank `rank` of `world`'s items of `order` (`batch::shard`; `pad`: a training share).
#[pyfunction]
fn plane_shard(order: Vec<u64>, rank: i64, world: i64, pad: bool) -> PyResult<Vec<u64>> {
    Ok(Shard::new(rank, world, pad).map_err(err)?.select(&order))
}

/// How many items rank `rank` of `world` serves of an epoch of `n`; an invalid rank raises.
#[pyfunction]
fn plane_shard_len(n: usize, rank: i64, world: i64, pad: bool) -> PyResult<usize> {
    Ok(Shard::new(rank, world, pad).map_err(err)?.len(n))
}

/// `torch.stack(tensors)` into a new tensor, any dtype, with the GIL released; page-locked
/// (torch's caching host allocator) with `pin`.
#[pyfunction]
#[pyo3(signature = (tensors, pin=false))]
pub fn plane_stack<'py>(tensors: Vec<Bound<'py, PyAny>>, pin: bool) -> PyResult<Bound<'py, PyAny>> {
    super::super::collate::stack_tensors(&tensors, None, None, &Dest::new(pin))
}

/// `items` (C-contiguous, of `shapes`, of the dtypes named `names`) stacked into a new tensor of
/// `dtype` with the GIL released, after `kernels::math::stack::stackable`'s `torch.stack` checks;
/// the one host copy, into `dest` (`tensor::alloc_empty`).
pub fn stack_new<'py>(
    py: Python<'py>,
    dtype: &Bound<'py, PyAny>,
    names: &[String],
    shapes: &[Vec<usize>],
    items: &[&[u8]],
    dest: &Dest<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    stackable(Stacked::Tensors, &names, shapes).map_err(err)?;
    let mut shape = vec![items.len()];
    shape.extend_from_slice(&shapes[0]);
    let t = threads_of(None)?;
    alloc_empty(py, dtype, &shape, dest, |dst| stack_threads(items, dst, t))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlanePass>()?;
    m.add_function(wrap_pyfunction!(plane_permutation, m)?)?;
    m.add_function(wrap_pyfunction!(plane_shard, m)?)?;
    m.add_function(wrap_pyfunction!(plane_shard_len, m)?)?;
    m.add_function(wrap_pyfunction!(plane_stack, m)?)
}
