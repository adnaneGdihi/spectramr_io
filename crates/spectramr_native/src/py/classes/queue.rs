//! `PlaneQueue`: the binding of the patch queue (`batch::queue`, the bookkeeping of
//! `data/volumes/patch_queue.py`). The Python queue passes its public attributes at each pop; the
//! fills, carry, shuffle and pop order are `batch::queue::Queue`'s.

use super::super::super::batch::queue::{Fill, Queue};
use super::super::plane::err;
use super::chain::plan_root;
use pyo3::prelude::*;
use pyo3::types::PyList;

#[pyclass(name = "PlaneQueue", module = "spectramr_native")]
pub struct PlaneQueue {
    q: Queue<Py<PyAny>>,
}

#[pymethods]
impl PlaneQueue {
    #[new]
    fn new() -> Self {
        PlaneQueue {
            q: Queue::default(),
        }
    }

    /// Subjects visited in the current subject pass.
    #[getter]
    fn sampled(&self) -> usize {
        self.q.sampled
    }

    #[getter]
    fn fill_index(&self) -> i64 {
        self.q.fill_index
    }

    /// An idle queue pickles with what it holds, as the owner's does.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let me = slf.borrow();
        let q = &me.q;
        let state = (
            PyList::new(py, q.patches.iter().map(|p| p.bind(py)))?,
            PyList::new(py, q.carry.iter().map(|p| p.bind(py)))?,
            q.sampled,
            q.subject_pass,
            q.fill_index,
        );
        (slf.get_type(), (), state)
            .into_pyobject(py)
            .map(|t| t.into_any())
    }

    fn __setstate__(&mut self, state: (Vec<Py<PyAny>>, Vec<Py<PyAny>>, usize, i64, i64)) {
        let q = &mut self.q;
        (q.patches, q.carry, q.sampled, q.subject_pass, q.fill_index) = state;
    }

    /// The next patch: a fill first when none is held (`next_visit()` returns one visit's
    /// patches and its subject pass, `seed` is the active scope seed).
    fn pop(
        &mut self,
        py: Python<'_>,
        next_visit: &Bound<'_, PyAny>,
        num_subjects: usize,
        seed: &Bound<'_, PyAny>,
        max_length: usize,
        shuffle: bool,
    ) -> PyResult<Py<PyAny>> {
        if self.q.patches.is_empty() {
            // The shuffle's key is the scope seed of the fill's start, before any visit runs.
            let root = if seed.is_none() {
                plan_root(py)?
            } else {
                Ok(seed.str()?.to_string())
            };
            let how = Fill {
                num_subjects,
                root,
                max_length,
                shuffle,
            };
            self.q.refill(how, || next_visit.call0()?.extract(), err)?;
        }
        self.q.patches.pop().ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(
                "pop from an empty queue: no subject has patches",
            )
        })
    }

    /// The held patches, in pop order reversed (the owner's `patches_list`).
    #[getter]
    fn patches_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.q.patches.iter().map(|p| p.bind(py)))
    }

    fn __len__(&self) -> usize {
        self.q.patches.len()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlaneQueue>()
}
