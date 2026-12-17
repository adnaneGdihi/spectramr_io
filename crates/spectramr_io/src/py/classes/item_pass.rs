//! The loader's per-item path, for every dataset: the batch loop is `batch::run::batch`; this
//! file says what one sample is (`ItemPath`). Every sample runs inside
//! `DrawScope(str(i), pass, seed, role)`, so its draws are keyed by `(seed or the plan's root,
//! pass, str(i))` and the subject's counter however it is produced.
//!
//! Lift: a stock `SubjectsDataset`'s subject is lifted and its transform runs as one stage chain,
//! with the GIL held only to lift, for the chain's Python steps and to hand back; bitwise
//! `copy.deepcopy` + `load` + `call_owned(transform, ...)`, though the dataset's subject is never
//! written (a Python step first gets a copy-on-write copy) and only a subject with an image not
//! yet loaded is deep-copied and loaded first. Any other dataset's item is `dataset[i]`.
//! Finish: a queue's subject loader samples the subject's visit (`visit`); the batch is the native
//! collate of the lifted subjects (the default collate) or the loader's `collate_fn` called on the
//! settled subjects (`item_slots`; with `out_slots` it writes straight into the batch's slab).
//! The pass's read order is handed to the reader cache first
//! (`item_schedule`), and each job moves its cursor. Errors carry the loader's note (`sample i, pass p, stage 'getitem' | 'load' |
//! 'transform' | 'sample'`, or the batch's `'collate'`). Peak memory per worker: one batch's stage
//! outputs plus the batch.

use super::super::super::batch::run::{ItemPath, batch};
use super::super::super::transforms::stage::{DrawKey, Missing, StageCtx};
use super::affinity::CpuSet;
use super::chain::{PyHost, plan_root};
use super::collate::collate;
use super::item_collate::{Host, native, settled};
use super::item_holes::Holes;
use super::item_slots::{self, Slots};
use super::item_stock::Stock;
use super::lift::Lifted;
use super::loader::PlanePass;
use super::slab::Dest;
use super::stages::Plan;
use super::subject::SubjectCore;
use super::visit::{Visit, patches};
use pyo3::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct ItemPass {
    dataset: Py<PyAny>,
    /// None: each item is `dataset[i]`.
    stock: Option<Stock>,
    batches: Vec<Vec<usize>>,
    plan: Plan,
    root: Result<String, Missing>,
    pass: i64,
    seed: Py<PyAny>,
    role: Option<String>,
    /// `draws.DrawScope` and `draws.reenter`, looked up once per pass.
    scope_class: Py<PyAny>,
    reenter: Py<PyAny>,
    /// The loader's `collate_fn`; None: the default (native) collate.
    collate: Option<Py<PyAny>>,
    /// A queue's visit: each job is one subject, sampled into patches.
    visit: Option<Visit>,
    /// Batches land in page-locked memory: the native collate writes them into one pinned slab
    /// per batch (`slab`), a `collate_fn` into its slab's out slots or is pinned once per
    /// distinct storage (`item_slots`).
    slots: Slots,
    /// The device item tier's hole scope (`item_holes`).
    holes: Holes,
    /// The most bytes a batch of this pass has needed: the next slab's size (`PlanePass`'s).
    slab_bytes: Arc<AtomicUsize>,
}

fn note(py: Python<'_>, e: PyErr, text: String) -> PyErr {
    let _ = e.value(py).call_method1("add_note", (text,));
    e
}

impl ItemPass {
    fn ctx(&self, i: usize, draws: u64, threads: usize) -> StageCtx {
        let key = self.root.clone().map(|root| DrawKey {
            root,
            pass: self.pass,
            sample: i.to_string(),
        });
        StageCtx::new(key, draws, threads)
    }

    fn noted(&self, py: Python<'_>, e: PyErr, i: usize, stage: &str) -> PyErr {
        let pass = self.pass;
        note(
            py,
            e,
            format!("spectramr.data.plane loader: sample {i}, pass {pass}, stage '{stage}'"),
        )
    }

    /// `draw_scope(i, pass_index=pass, seed=seed, role=role)`'s scope.
    fn scope<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyAny>> {
        let scope = (self.scope_class.bind(py)).call1((i.to_string(), self.pass, &self.seed))?;
        if let Some(role) = &self.role {
            scope.setattr("role", role)?;
        }
        Ok(scope)
    }

    /// `dataset[i]` inside the sample's scope.
    fn get_item<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyAny>> {
        let cm = self.reenter.bind(py).call1((self.scope(py, i)?,))?;
        cm.call_method0("__enter__")?;
        let item = self.dataset.bind(py).get_item(i);
        let none = py.None();
        cm.call_method1("__exit__", (&none, &none, &none))?;
        item
    }

    /// The stock lift: the subject, its chain host and the draw context.
    fn lift_chain(&self, stock: &Stock, i: usize) -> PyResult<Host<'_>> {
        // On a pool worker this is 1: the kernels of one item do not start threads of their own.
        let threads = super::super::plane::threads_of(None)?;
        Python::attach(|py| {
            // Without `load_getitem` the file is read when the chain first lifts the image, so a
            // read error is the 'transform' stage's.
            let mut stage = "load";
            let lifted = stock.source(py, i).and_then(|(s, shared)| {
                if !stock.load {
                    stage = "transform";
                }
                let lifted = Lifted::new(&s)?;
                let mut host = PyHost::new(&self.plan, &s, lifted);
                host.copy_first = shared;
                host.scope = Some(self.scope(py, i)?.unbind());
                let ctx = self.ctx(i, s.cast::<SubjectCore>()?.get().draws(), threads);
                Ok(Host::Chain(host, ctx))
            });
            lifted.map_err(|e| self.noted(py, e, i, stage))
        })
    }

    /// The patches of sample `i`'s visit.
    fn visit(&self, v: &Visit, i: usize, h: &mut Host<'_>) -> PyResult<Py<PyAny>> {
        let key = self.root.clone().map(|root| DrawKey {
            root,
            pass: self.pass,
            sample: format!("patch:{i}"),
        });
        let threads = super::super::plane::threads_of(None)?;
        match h {
            Host::Chain(host, ctx) => patches(v, host, ctx, key, threads),
            Host::Item(item) => {
                let (mut host, mut ctx) = Python::attach(|py| -> PyResult<_> {
                    let item = item.bind(py);
                    let draws = item.cast::<SubjectCore>()?.get().draws();
                    Ok((PyHost::held(&self.plan, item), self.ctx(i, draws, threads)))
                })?;
                patches(v, &mut host, &mut ctx, key, threads)
            }
        }
    }

    /// The batch: the loader's `collate_fn` on the samples, or the native collate.
    fn collated(
        &self,
        py: Python<'_>,
        idx: &[usize],
        hosts: Vec<Host<'_>>,
        patches: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let mut hosts = hosts;
        // A `collate_fn` allocates its own (`item_slots`): no slab here.
        let dest = if self.slots.pin && self.collate.is_none() {
            Dest::slab(py, self.slab_bytes.load(Ordering::Relaxed))?
        } else {
            Dest::new(false)
        };
        let out = match (&self.collate, patches) {
            (None, None) => match native(py, &mut hosts, &dest) {
                Ok(b) => self.holes.wrap(py, &hosts, b),
                Err(e) => {
                    self.holes.abandon(py, &hosts);
                    Err(e)
                }
            },
            (f, patches) => {
                let samples = match patches {
                    Some(p) => vec![p.into_bound(py)],
                    None => settled(py, hosts)?,
                };
                match f {
                    Some(f) => {
                        item_slots::collate_fn(f.bind(py), samples, &self.slots, &self.slab_bytes)
                    }
                    None => collate(py, &samples, None, &dest).map(|b| b.into_any()),
                }
            }
        };
        self.slab_bytes.fetch_max(dest.need(), Ordering::Relaxed);
        let pass = self.pass;
        out.map(Bound::unbind).map_err(|e| {
            let text = format!(
                "spectramr.data.plane loader: samples {idx:?}, pass {pass}, stage 'collate'"
            );
            note(py, e, text)
        })
    }
}

impl ItemPath for ItemPass {
    type Host<'a> = Host<'a>;
    type Out = Py<PyAny>;
    type Err = PyErr;

    fn enter<R>(&self, f: impl FnOnce() -> R) -> R {
        Python::attach(|_| f())
    }

    fn lift(&self, i: usize) -> PyResult<Host<'_>> {
        if let Some(stock) = &self.stock {
            return self.lift_chain(stock, i);
        }
        Python::attach(|py| {
            let item = (self.holes)
                .read(py, |py| self.get_item(py, i))
                .map_err(|e| self.noted(py, e, i, "getitem"))?;
            Ok(Host::Item(item.unbind()))
        })
    }

    fn run(&self, i: usize, h: &mut Host<'_>) -> PyResult<()> {
        let (Host::Chain(host, ctx), Some(stock)) = (h, &self.stock) else {
            return Ok(());
        };
        stock.node.run(host, ctx).map_err(|e| {
            Python::attach(|py| {
                let e = host
                    .error
                    .take()
                    .unwrap_or_else(|| super::super::plane::err(e));
                self.noted(py, e, i, "transform")
            })
        })
    }

    fn finish(&self, idx: &[usize], mut hosts: Vec<Host<'_>>) -> PyResult<Py<PyAny>> {
        let patches = match &self.visit {
            // A queue's subject loader: one subject per job, its patches the job's sample.
            Some(v) => Some(
                self.visit(v, idx[0], &mut hosts[0])
                    .map_err(|e| Python::attach(|py| self.noted(py, e, idx[0], "sample")))?,
            ),
            None => None,
        };
        Python::attach(|py| self.collated(py, idx, hosts, patches))
    }
}

/// A loader pass of `dataset` (see the module doc); `stock` when it is a `SubjectsDataset` with
/// the stock `__getitem__`, `collate` None for the default collate, `pin` for page-locked
/// batches (each distinct storage once, so linked keys stay one buffer), `cpus` the CPUs the
/// worker threads bind to (`affinity`; validated, reported back as the pass's `.cpus`),
/// `out_slots` for a `collate` that writes into the batch's slab (`item_slots`).
#[pyfunction]
#[pyo3(signature = (dataset, stock, batches, pass, seed, role, workers, window, collate=None, visit=None, pin=false, cpus=None, out_slots=false))]
#[allow(clippy::too_many_arguments)]
fn plane_item_pass(
    py: Python<'_>,
    dataset: Py<PyAny>,
    stock: bool,
    batches: Vec<Vec<usize>>,
    pass: i64,
    seed: Py<PyAny>,
    role: Option<String>,
    workers: usize,
    window: usize,
    collate: Option<Py<PyAny>>,
    visit: Option<(Bound<'_, PyAny>, usize, usize)>,
    pin: bool,
    cpus: Option<Vec<usize>>,
    out_slots: bool,
) -> PyResult<PlanePass> {
    item_slots::check(collate.as_ref().map(|f| f.bind(py)), out_slots)?;
    let bind = cpus
        .as_deref()
        .map(|c| CpuSet::of(c, workers))
        .transpose()?;
    let visit = visit
        .map(|(sampler, per_volume, max_length)| Visit::new(&sampler, per_volume, max_length))
        .transpose()?;
    let mut plan = Plan::default();
    let stock = if stock {
        Some(Stock::of(dataset.bind(py), &mut plan)?)
    } else {
        None
    };
    let root = if seed.is_none(py) {
        plan_root(py)?
    } else {
        Ok(seed.bind(py).str()?.to_string())
    };
    let draws = py.import("spectramr.data.plane.draws")?;
    let jobs = batches.len();
    let sched =
        super::item_schedule::register(py, dataset.bind(py), &batches, pass, seed.bind(py))?;
    let slab_bytes = Arc::new(AtomicUsize::new(0));
    let holes = Holes::new(stock.is_none() && collate.is_none() && visit.is_none());
    let pass_ = Arc::new(ItemPass {
        dataset,
        stock,
        batches,
        plan,
        root,
        pass,
        seed,
        role,
        scope_class: draws.getattr("DrawScope")?.unbind(),
        reenter: draws.getattr("reenter")?.unbind(),
        collate,
        visit,
        slots: Slots { pin, out_slots },
        holes,
        slab_bytes: Arc::clone(&slab_bytes),
    });
    let mut live = PlanePass::of(jobs, workers, window, move |k| {
        if let Some(set) = &bind {
            set.enter()?;
        }
        if let Some(s) = &sched {
            s.advance(k);
        }
        batch(&*pass_, &pass_.batches[k])
    })?;
    live.cpus = cpus;
    live.slab_bytes = slab_bytes;
    Ok(live)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_item_pass, m)?)
}
