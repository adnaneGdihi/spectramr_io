//! The one runner of the plane's stages: a transform's call, a `Compose`/`OneOf` tree, and an
//! `apply_transform` all lift the subject once, run their nodes with the GIL released and hand
//! the results back (`lift`). A Python step takes the GIL for itself alone: the subject's current
//! state is handed back into the Python subject (copy-on-write images materialised by
//! `call_owned`, as before any Python code), `call_owned(transform, subject)` runs, and its
//! result is lifted again. Draws are keyed by the active `draw_scope` (`draws.stage_key`) and the
//! subject's counter, exactly as the Python draws were. Peak memory: the stages' outputs.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::super::sample::subject::Stage as Record;
use super::super::super::sample::subject::Subject;
use super::super::super::transforms::stage::chain::passes;
use super::super::super::transforms::stage::{DrawKey, Gate, Host, Missing, Node, StageCtx};
use super::super::plane::err;
use super::lift::{Lifted, meta_object};
use super::stages::{self, Plan, Template};
use super::subject::SubjectCore;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// The draw key of the active scope.
pub fn key(py: Python<'_>) -> PyResult<std::result::Result<DrawKey, Missing>> {
    let k = py
        .import("spectramr.data.plane.draws")?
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
        .import("spectramr.data.plane.draws")?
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
    let d = match &plan.templates[owner as usize] {
        Template::Own(d) | Template::Twin(d) => d.bind(py).copy()?,
    };
    for (k, v) in &r.params {
        d.set_item(k, meta_object(py, v)?)?;
    }
    Ok(PyTuple::new(
        py,
        [r.name.clone().into_pyobject(py)?.into_any(), d.into_any()],
    )?
    .into_any())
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
}

impl<'p> PyHost<'p> {
    pub fn new(plan: &'p Plan, work: &Bound<'_, PyAny>, lifted: Lifted) -> Self {
        PyHost {
            lifted: Some(lifted),
            work: work.clone().unbind(),
            plan,
            error: None,
            copy_first: false,
            scope: None,
        }
    }

    pub fn hand_back(&mut self, py: Python<'_>, ctx: &mut StageCtx) -> PyResult<()> {
        if let Some(l) = self.lifted.take() {
            let plan = self.plan;
            l.hand_back(self.work.bind(py), ctx.draws, &ctx.owners, &|o, r| {
                record(py, plan, o, r)
            })?;
            ctx.owners.clear();
        }
        warn(py, ctx)
    }

    fn step(&mut self, py: Python<'_>, id: u32, ctx: &mut StageCtx) -> PyResult<()> {
        if std::mem::take(&mut self.copy_first) {
            self.work = self
                .work
                .bind(py)
                .call_method1("_plane_copy", (false,))?
                .unbind();
        }
        self.hand_back(py, ctx)?;
        let call_owned = CALL_OWNED.import(py, "spectramr.data.plane.compose", "call_owned")?;
        let f = self.plan.python[id as usize].bind(py);
        let out = match &self.scope {
            None => call_owned.call1((f, self.work.bind(py)))?,
            Some(scope) => {
                let cm = REENTER
                    .import(py, "spectramr.data.plane.draws", "reenter")?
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
        self.lifted = Some(Lifted::new(&out)?);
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
    let py = work.py();
    let draws = work.cast::<SubjectCore>()?.get().draws();
    let mut ctx = ctx_for(py, draws)?;
    let mut host = PyHost::new(plan, work, Lifted::new(work)?);
    let r = py.detach(|| {
        if apply_only {
            node.apply(&mut host, &mut ctx)
        } else {
            node.run(&mut host, &mut ctx)
        }
    });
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
    let g = Gate {
        p: op.getattr("probability")?.extract()?,
        name: op.getattr("name")?.extract()?,
    };
    let mut ctx = ctx_for(op.py(), subject.get().draws())?;
    let pass = passes(&g, &mut ctx).map_err(err)?;
    subject.get().set_draws(ctx.draws);
    Ok(pass)
}

/// `apply_transform` of a stock operation: its stage on `subject`, in place, with the inputs
/// Python derived (`overrides`); no gate and no record of its own.
#[pyfunction]
#[pyo3(signature = (op, subject, overrides=None))]
fn plane_stage_apply<'py>(
    op: &Bound<'py, PyAny>,
    subject: &Bound<'py, PyAny>,
    overrides: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut plan = Plan::default();
    let kind: String = op.getattr("_plane_stage")?.extract()?;
    let stage = stages::stage(&kind, op, overrides, &mut plan)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{kind}: its Python inputs were not given to the stage"
        ))
    })?;
    let base = PyDict::new(op.py());
    for k in ["include", "exclude", "copy"] {
        base.set_item(k, op.getattr(k)?)?;
    }
    plan.templates.push(Template::Twin(base.unbind()));
    let node = Node::Stage {
        gate: Gate { p: 1.0, name: kind },
        stage,
        records: false,
        id: 0,
    };
    run(&plan, &node, subject, true)
}

/// `Compose.apply_transform`: the members as one chain on `subject`, which the caller owns.
#[pyfunction]
fn plane_chain_apply<'py>(
    op: &Bound<'py, PyAny>,
    subject: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    match plan_of(op)? {
        Some((plan, node)) => run(&plan, &node, subject, true),
        None => Err(PyTypeError::new_err(
            "only a Compose or OneOf runs as a chain",
        )),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_stage_apply, m)?)?;
    m.add_function(wrap_pyfunction!(plane_chain_apply, m)?)
}
