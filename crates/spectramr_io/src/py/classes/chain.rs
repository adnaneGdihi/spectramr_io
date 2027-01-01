//! The one runner of the plane's stages: a transform's call, a `Compose`/`OneOf` tree, and an
//! `apply_transform` all lift the subject once, run their nodes with the GIL released and hand
//! the results back (`lift`). A Python step takes the GIL for itself alone: the subject's current
//! state is handed back into the Python subject (copy-on-write images materialised by
//! `call_owned`, as before any Python code), `call_owned(transform, subject)` runs, and its
//! result is lifted again. Draws are keyed by the active `draw_scope` (`draws.stage_key`) and the
//! subject's counter, exactly as the Python draws were. Peak memory: the stages' outputs.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::super::rng::replay::Replay;
use super::super::super::sample::subject::Stage as Record;
use super::super::super::sample::subject::Subject;
use super::super::super::transforms::stage::chain::passes;
use super::super::super::transforms::stage::{DrawKey, Host, Missing, Node, StageCtx};
use super::super::plane::err;
use super::lift::{Kept, Lifted};
use super::meta_py::{As, meta_out};
use super::stages::{self, Plan};
use super::subject::SubjectCore;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// The draw key of the active scope.
pub fn key(py: Python<'_>) -> PyResult<std::result::Result<DrawKey, Missing>> {
    let k = py
        .import("spectramr_io.subjects.draws")?
        .call_method0("stage_key")?;
    if k.is_none() {
        return Ok(Err(Missing::Scope));
    }
    let (root, pass, sample): (Bound<'_, PyAny>, i64, String) = k.extract()?;
    if root.is_none() {
        return Ok(Err(Missing::Root));
    }
    let root = root.str()?.to_string();
    Ok(Ok(DrawKey { root, pass, sample }))
}

/// The installed plan's root of the per-sample stream (`Missing::Root` without a plan).
pub fn plan_root(py: Python<'_>) -> PyResult<std::result::Result<String, Missing>> {
    let r = py
        .import("spectramr_io.subjects.draws")?
        .call_method0("plan_root")?;
    Ok(if r.is_none() {
        Err(Missing::Root)
    } else {
        Ok(r.str()?.to_string())
    })
}

pub fn ctx_for(py: Python<'_>, draws: u64) -> PyResult<StageCtx> {
    let threads =
        scoped_par::threads().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.0))?;
    Ok(StageCtx::new(key(py)?, draws, threads))
}

/// A history entry as the `(name, arguments)` tuple the Python transforms append.
pub fn record<'py>(
    py: Python<'py>,
    plan: &Plan,
    owner: u32,
    r: &Record,
) -> PyResult<Bound<'py, PyAny>> {
    let entry = plan.templates[owner as usize]
        .bind(py)
        .get_item(&r.name)?
        .ok_or_else(|| {
            PyTypeError::new_err(format!("no history template is tagged {:?}", r.name))
        })?;
    let (name, args): (Bound<'py, PyAny>, Bound<'py, PyDict>) = entry.extract()?;
    let d = args.copy()?;
    for (k, v) in &r.params {
        d.set_item(k, meta_out(py, v, As::Python)?)?;
    }
    Ok(PyTuple::new(py, [name, d.into_any()])?.into_any())
}

pub fn warn(py: Python<'_>, ctx: &mut StageCtx) -> PyResult<()> {
    if ctx.warnings.is_empty() {
        return Ok(());
    }
    let warnings = py.import("warnings")?;
    let category = py.import("builtins")?.getattr("RuntimeWarning")?;
    for w in ctx.warnings.drain(..) {
        warnings.call_method1("warn", (w.message, &category, 2))?;
    }
    Ok(())
}

/// The host of one subject's chain. `copy_first`: `work` is not the caller's to write (a
/// dataset's subject), so the first Python step copies it (copy-on-write) before handing back.
/// `scope`: a `DrawScope` re-entered around each Python step (the loader's per-sample scope).
static CALL_OWNED: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
static REENTER: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();

pub struct PyHost<'p> {
    pub lifted: Option<Lifted>,
    pub work: Py<PyAny>,
    pub plan: &'p Plan,
    pub error: Option<PyErr>,
    pub copy_first: bool,
    pub scope: Option<Py<PyAny>>,
    /// What the last hand-back left as lifted, for the re-lift after a Python step.
    kept: Kept,
}

impl<'p> PyHost<'p> {
    pub fn new(plan: &'p Plan, work: &Bound<'_, PyAny>, lifted: Lifted) -> Self {
        PyHost {
            lifted: Some(lifted),
            ..Self::held(plan, work)
        }
    }

    /// A subject no stage has lifted (a dataset's own item): settling it only warns.
    pub fn held(plan: &'p Plan, work: &Bound<'_, PyAny>) -> Self {
        PyHost {
            lifted: None,
            work: work.clone().unbind(),
            plan,
            error: None,
            copy_first: false,
            scope: None,
            kept: Kept::default(),
        }
    }

    /// Before Python reads the subject: the copying call's one copy, if still owed, then the
    /// hand-back of what the stages changed.
    pub fn settle(&mut self, py: Python<'_>, ctx: &mut StageCtx) -> PyResult<()> {
        if std::mem::take(&mut self.copy_first) {
            self.work = (self.work.bind(py))
                .call_method1("_plane_copy", (false,))?
                .unbind();
        }
        self.hand_back(py, ctx)
    }

    pub fn hand_back(&mut self, py: Python<'_>, ctx: &mut StageCtx) -> PyResult<()> {
        if let Some(l) = self.lifted.take() {
            let plan = self.plan;
            self.kept = l.hand_back(self.work.bind(py), ctx.draws, &ctx.owners, &|o, r| {
                record(py, plan, o, r)
            })?;
            ctx.owners.clear();
        }
        warn(py, ctx)
    }

    fn step(&mut self, py: Python<'_>, id: u32, ctx: &mut StageCtx) -> PyResult<()> {
        self.settle(py, ctx)?;
        let call_owned = CALL_OWNED.import(py, "spectramr_io.subjects.compose", "call_owned")?;
        let f = self.plan.python[id as usize].bind(py);
        let out = match &self.scope {
            None => call_owned.call1((f, self.work.bind(py)))?,
            Some(scope) => {
                let cm = REENTER
                    .import(py, "spectramr_io.subjects.draws", "reenter")?
                    .call1((scope,))?;
                cm.call_method0("__enter__")?;
                let r = call_owned.call1((f, self.work.bind(py)));
                let none = py.None();
                cm.call_method1("__exit__", (&none, &none, &none))?;
                r?
            }
        };
        let core = out.cast::<SubjectCore>().map_err(|_| {
            PyTypeError::new_err(format!(
                "a transform in the chain returned {}, not a Subject",
                out.get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_default()
            ))
        })?;
        ctx.draws = core.get().draws();
        self.lifted = Some(Lifted::relift(&out, std::mem::take(&mut self.kept))?);
        self.work = out.unbind();
        Ok(())
    }
}

impl Host for PyHost<'_> {
    fn subject(&mut self) -> &mut Subject<'static> {
        // A chain stops at its first error, so a failed step's missing subject is never asked for.
        &mut self
            .lifted
            .as_mut()
            .expect("the subject is lifted between steps")
            .subject
    }

    fn python(&mut self, id: u32, ctx: &mut StageCtx) -> Result<()> {
        Python::attach(|py| self.step(py, id, ctx)).map_err(|e| {
            self.error = Some(e);
            Error::Runtime("a Python step of the chain raised".into())
        })
    }
}

/// Run `node` on `work` (gate included unless `apply_only`); the subject the chain ends on.
pub fn run<'py>(
    plan: &Plan,
    node: &Node,
    work: &Bound<'py, PyAny>,
    apply_only: bool,
) -> PyResult<Bound<'py, PyAny>> {
    run_replaying(plan, node, work, apply_only, Replay::default())
}

/// [`run`] with `replay` injected into the scope; a value the call does not consume is refused.
pub fn run_replaying<'py>(
    plan: &Plan,
    node: &Node,
    work: &Bound<'py, PyAny>,
    apply_only: bool,
    replay: Replay,
) -> PyResult<Bound<'py, PyAny>> {
    let py = work.py();
    let draws = work.cast::<SubjectCore>()?.get().draws();
    let mut ctx = ctx_for(py, draws)?;
    ctx.scope.replay = replay;
    let mut host = PyHost::new(plan, work, Lifted::new(work)?);
    let r = py.detach(|| {
        if apply_only {
            node.apply(&mut host, &mut ctx)
        } else {
            node.run(&mut host, &mut ctx)
        }
    });
    let r = r.and_then(|()| ctx.scope.finish());
    let back = host.hand_back(py, &mut ctx);
    match r {
        Ok(()) => back.map(|()| host.work.into_bound(py)),
        Err(e) => Err(host.error.take().unwrap_or_else(|| err(e))),
    }
}

/// The node of a transform being called, unless only Python can run it.
pub fn plan_of(op: &Bound<'_, PyAny>) -> PyResult<Option<(Plan, Node)>> {
    let mut plan = Plan::default();
    let node = stages::node(op, &mut plan)?;
    Ok(match node {
        Node::Python { .. } => None,
        n => Some((plan, n)),
    })
}

/// The protocol's gate on `subject` (its counter advances); false when the call is skipped.
pub fn gate_passes(op: &Bound<'_, PyAny>, subject: &Bound<'_, SubjectCore>) -> PyResult<bool> {
    let g = super::stages::gate(op)?;
    let mut ctx = ctx_for(op.py(), subject.get().draws())?;
    let pass = passes(&g, &mut ctx).map_err(err)?;
    subject.get().set_draws(ctx.draws);
    Ok(pass)
}
