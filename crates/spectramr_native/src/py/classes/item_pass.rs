//! The loader's per-item path in Rust: for a stock `SubjectsDataset` whose transform is a plane
//! chain and the default collate, a batch is subject lift -> chain -> collate, and the GIL is
//! held only to lift each subject (tensor views, affines), for the chain's Python steps, and to
//! build the batch dict around the stacked arrays.
//!
//! Per sample, bitwise the Python path (`loader._item`, `call_owned`, `_collate`): the draws
//! are keyed by `(seed or the plan's root, pass, str(index))` and the subject's counter; the
//! dataset's subject is never written (a Python step first gets a copy-on-write copy, inside a
//! `DrawScope` of the sample that persists across steps); a subject with an image not yet loaded
//! is deep-copied and loaded first, as the Python path does. Errors carry the Python path's note
//! (`sample i, pass p, stage 'load' | 'transform'`, or the batch's `'collate'`). Peak memory per
//! worker: the stage outputs of one batch plus the stacked batch (about twice the batch).
//! A queue's pass runs each subject's visit instead of the collate (`visit`).

use super::super::super::transforms::stage::{DrawKey, Missing, Node, StageCtx};
use super::chain::{PyHost, warn};
use super::collate::collate;
use super::image::ImageCore;
use super::lift::Lifted;
use super::loader::PlanePass;
use super::stages::{self, Plan};
use super::subject::{SubjectCore, dict};
use super::visit::{Visit, patches};
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::Arc;

struct ItemPass {
    subjects: Py<PyList>,
    batches: Vec<Vec<usize>>,
    plan: Plan,
    node: Node,
    root: Result<String, Missing>,
    pass: i64,
    seed: Py<PyAny>,
    load: bool,
    /// A queue's visit: each job is one subject, sampled into patches instead of collated.
    visit: Option<Visit>,
}

fn note(py: Python<'_>, e: PyErr, text: String) -> PyErr {
    let _ = e.value(py).call_method1("add_note", (text,));
    e
}

impl ItemPass {
    /// The sample's subject and its lift: the dataset's own, or a loaded deep copy.
    fn source<'py>(&self, py: Python<'py>, i: usize) -> PyResult<(Bound<'py, PyAny>, bool)> {
        let s = self.subjects.bind(py).get_item(i)?;
        let core = s.cast::<SubjectCore>()?;
        let mut loaded = true;
        for (_, v) in dict(core)?.iter() {
            if let Ok(image) = v.cast::<ImageCore>() {
                loaded &= image.get().is_loaded_flag();
            }
        }
        if loaded {
            return Ok((s, true));
        }
        let copy = py.import("copy")?.call_method1("deepcopy", (&s,))?;
        if self.load {
            copy.call_method0("load")?;
        }
        Ok((copy, false))
    }

    fn ctx(&self, i: usize, draws: u64, threads: usize) -> StageCtx {
        let key = self.root.clone().map(|root| DrawKey {
            root,
            pass: self.pass,
            sample: i.to_string(),
        });
        StageCtx::new(key, draws, threads)
    }

    fn batch(&self, k: usize) -> PyResult<Py<PyAny>> {
        let idx = &self.batches[k];
        let pass = self.pass;
        // On a pool worker this is 1: the kernels of one item do not start threads of their own.
        let threads = super::super::plane::threads_of(None)?;
        let mut hosts = Vec::with_capacity(idx.len());
        let mut ctxs = Vec::with_capacity(idx.len());
        Python::attach(|py| -> PyResult<()> {
            let draws = py.import("spectramr.data.plane.draws")?;
            for &i in idx {
                // Without `load_getitem` the Python path reads a file when the chain first
                // lifts the image, so a read error is the 'transform' stage's.
                let mut stage = "load";
                let lifted = self.source(py, i).and_then(|(s, shared)| {
                    if !self.load {
                        stage = "transform";
                    }
                    let lifted = Lifted::new(&s)?;
                    let mut host = PyHost::new(&self.plan, &s, lifted);
                    host.copy_first = shared;
                    let scope =
                        draws
                            .getattr("DrawScope")?
                            .call1((i.to_string(), pass, &self.seed))?;
                    host.scope = Some(scope.unbind());
                    ctxs.push(self.ctx(i, s.cast::<SubjectCore>()?.get().draws(), threads));
                    Ok(host)
                });
                let host = lifted.map_err(|e| {
                    note(
                        py,
                        e,
                        format!(
                            "spectramr.data.plane loader: sample {i}, pass {pass}, stage '{stage}'"
                        ),
                    )
                })?;
                hosts.push(host);
            }
            Ok(())
        })?;
        for (n, (host, ctx)) in hosts.iter_mut().zip(ctxs.iter_mut()).enumerate() {
            if let Err(e) = self.node.run(host, ctx) {
                return Python::attach(|py| {
                    let e = host
                        .error
                        .take()
                        .unwrap_or_else(|| super::super::plane::err(e));
                    let i = idx[n];
                    Err(note(
                        py,
                        e,
                        format!(
                            "spectramr.data.plane loader: sample {i}, pass {pass}, stage 'transform'"
                        ),
                    ))
                });
            }
        }
        if let Some(v) = &self.visit {
            let i = idx[0];
            let key = self.root.clone().map(|root| DrawKey {
                root,
                pass,
                sample: format!("patch:{i}"),
            });
            return patches(v, &mut hosts[0], &mut ctxs[0], key, threads).map_err(|e| {
                Python::attach(|py| {
                    let text = format!(
                        "spectramr.data.plane loader: sample {i}, pass {pass}, stage 'sample'"
                    );
                    note(py, e, text)
                })
            });
        }
        Python::attach(|py| {
            for ctx in &mut ctxs {
                warn(py, ctx)?;
            }
            let subjects: Vec<Bound<'_, PyAny>> =
                hosts.iter().map(|h| h.work.bind(py).clone()).collect();
            let lifted: Vec<_> = hosts
                .iter()
                .map(|h| &h.lifted.as_ref().expect("lifted after the chain").subject)
                .collect();
            collate(py, &subjects, Some(&lifted))
                .map(|b| b.into_any().unbind())
                .map_err(|e| note(py, e, format!("spectramr.data.plane loader: samples {idx:?}, pass {pass}, stage 'collate'")))
        })
    }
}

/// A loader pass whose items run as Rust chains (see the module doc).
#[pyfunction]
#[pyo3(signature = (subjects, transform, batches, pass, seed, load, workers, window, visit=None))]
#[allow(clippy::too_many_arguments)]
fn plane_item_pass(
    py: Python<'_>,
    subjects: Py<PyList>,
    transform: &Bound<'_, PyAny>,
    batches: Vec<Vec<usize>>,
    pass: i64,
    seed: Py<PyAny>,
    load: bool,
    workers: usize,
    window: usize,
    visit: Option<(Bound<'_, PyAny>, usize, usize)>,
) -> PyResult<PlanePass> {
    let visit = visit
        .map(|(sampler, per_volume, max_length)| Visit::new(&sampler, per_volume, max_length))
        .transpose()?;
    let mut plan = Plan::default();
    let node = if transform.is_none() {
        Node::Compose {
            gate: super::super::super::transforms::stage::Gate {
                p: 1.0,
                name: "Compose".into(),
            },
            children: Vec::new(),
        }
    } else {
        stages::node(transform, &mut plan)?
    };
    let root = if seed.is_none(py) {
        super::chain::plan_root(py)?
    } else {
        Ok(seed.bind(py).str()?.to_string())
    };
    let jobs = batches.len();
    let pass_ = Arc::new(ItemPass {
        subjects,
        batches,
        plan,
        node,
        root,
        pass,
        seed,
        load,
        visit,
    });
    PlanePass::of(jobs, workers, window, move |k| pass_.batch(k))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_item_pass, m)?)
}
