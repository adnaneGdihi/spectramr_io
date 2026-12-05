//! `PlaneQueue`: the patch queue's bookkeeping (`data/volumes/patch_queue.py`), in Rust.
//!
//! A fill takes the remainder carried from the last one, then whole visits (each the patch list a
//! visit job returns) until `max_length` patches are held or every subject of the pass has been
//! visited; the patches of a visit that do not fit are carried into the next fill. A fill then
//! shuffles in `draw_scope("queue.shuffle", pass_index=fill)`, the scope's first
//! `"Queue.shuffle_patches"` draw, keyed by the seed active when the fill starts; the list is
//! reversed and popped from the end. Peak memory: `max_length` patches plus one visit's remainder.

use super::super::super::rng::Stream;
use super::super::super::transforms::stage::{DrawKey, StageCtx};
use super::super::plane::err;
use super::chain::plan_root;
use pyo3::prelude::*;
use pyo3::types::PyList;

#[pyclass(name = "PlaneQueue", module = "spectramr_native")]
pub struct PlaneQueue {
    patches: Vec<Py<PyAny>>,
    carry: Vec<Py<PyAny>>,
    /// Subjects visited in the current subject pass, and that pass's index.
    #[pyo3(get)]
    sampled: usize,
    subject_pass: i64,
    #[pyo3(get)]
    fill_index: i64,
}

/// One fill's inputs, read from the Python queue at each pop (its attributes are public).
#[derive(Clone, Copy)]
struct Fill<'a, 'py> {
    next_visit: &'a Bound<'py, PyAny>,
    num_subjects: usize,
    seed: &'a Bound<'py, PyAny>,
    max_length: usize,
    shuffle: bool,
}

impl PlaneQueue {
    fn fill(&mut self, py: Python<'_>, how: &Fill<'_, '_>) -> PyResult<()> {
        let Fill {
            next_visit,
            num_subjects,
            seed,
            max_length,
            shuffle,
        } = *how;
        // The shuffle's key is the scope seed of the fill's start, before any visit runs.
        let root = if seed.is_none() {
            plan_root(py)?
        } else {
            Ok(seed.str()?.to_string())
        };
        self.patches.append(&mut self.carry);
        loop {
            // `next_visit()` is `(patches, subject pass)`; a new pass restarts the count.
            let (visit, pass): (Bound<'_, PyList>, i64) = next_visit.call0()?.extract()?;
            if pass != self.subject_pass {
                self.subject_pass = pass;
                self.sampled = 0;
            }
            let free = max_length.saturating_sub(self.patches.len());
            for (k, p) in visit.iter().enumerate() {
                if k < free {
                    self.patches.push(p.unbind());
                } else {
                    self.carry.push(p.unbind());
                }
            }
            self.sampled += 1;
            if self.patches.len() >= max_length || self.sampled >= num_subjects {
                break;
            }
        }
        if shuffle {
            let key = root.map(|root| DrawKey {
                root,
                pass: self.fill_index,
                sample: "queue.shuffle".into(),
            });
            let ctx = StageCtx::new(key, 0, 1);
            let seed = ctx.seed_of("Queue.shuffle_patches", "s0").map_err(err)?;
            let mut order = vec![0u64; self.patches.len()];
            Stream::from_seed(seed)
                .permutation_into(0, &mut order)
                .map_err(err)?;
            let mut old: Vec<Option<Py<PyAny>>> = self.patches.drain(..).map(Some).collect();
            self.patches = order
                .iter()
                .map(|&i| old[i as usize].take().expect("a permutation"))
                .collect();
        }
        self.fill_index += 1;
        Ok(())
    }
}

#[pymethods]
impl PlaneQueue {
    #[new]
    fn new() -> Self {
        PlaneQueue {
            patches: Vec::new(),
            carry: Vec::new(),
            sampled: 0,
            subject_pass: -1,
            fill_index: 0,
        }
    }

    /// An idle queue pickles with what it holds, as the owner's does.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let q = slf.borrow();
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
        (
            self.patches,
            self.carry,
            self.sampled,
            self.subject_pass,
            self.fill_index,
        ) = state;
    }

    /// The next patch: a fill first when none is held (`next_visit()` returns one visit's
    /// patches, `seed` is the active scope seed).
    fn pop(
        &mut self,
        py: Python<'_>,
        next_visit: &Bound<'_, PyAny>,
        num_subjects: usize,
        seed: &Bound<'_, PyAny>,
        max_length: usize,
        shuffle: bool,
    ) -> PyResult<Py<PyAny>> {
        if self.patches.is_empty() {
            let how = Fill {
                next_visit,
                num_subjects,
                seed,
                max_length,
                shuffle,
            };
            self.fill(py, &how)?;
            self.patches.reverse();
        }
        self.patches.pop().ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(
                "pop from an empty queue: no subject has patches",
            )
        })
    }

    /// The held patches, in pop order reversed (the owner's `patches_list`).
    #[getter]
    fn patches_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.patches.iter().map(|p| p.bind(py)))
    }

    fn __len__(&self) -> usize {
        self.patches.len()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlaneQueue>()
}
