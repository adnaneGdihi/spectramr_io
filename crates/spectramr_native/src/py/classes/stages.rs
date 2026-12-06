//! The tree of stages a plane transform object builds: `Compose` and `OneOf` (exact classes)
//! become tree nodes, a stock operation its `transforms::stage` (`stage_args`), anything else
//! callable a Python step.
//!
//! A class opts in by naming its stage in its own `__dict__` (`_plane_stage = "Flip"`), so a
//! subclass, which may override any hook, runs as a Python step instead. A stock transform whose
//! arguments need Python per call (a `keep`, a callable or label-map mask, a file target, an axis
//! named by orientation) is also a Python step; its `apply_transform` passes those inputs to the
//! same stage (`overrides`). Each stage node keeps `_plane_templates()`: per history tag the
//! `(name, arguments)` its records are built from, the drawn arguments filled in at hand-back.
//! Peak memory: the stage arguments (mask tensors are borrowed, not copied).

use super::super::super::sample::array::Array;
use super::super::super::transforms::stage::{Gate, Node, PerImage, Select};
use super::lift_entries::{Held, borrow_tensor};
use super::stage_args;
use super::transform::TransformCore;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

/// A built tree: the node ids index `templates` (stages) and `python` (Python steps).
#[derive(Default)]
pub struct Plan {
    /// Per stage node, `{tag: (name, arguments)}`.
    pub templates: Vec<Py<PyDict>>,
    pub python: Vec<Py<PyAny>>,
    /// Tensors that stage arguments (masks) borrow.
    pub held: Vec<Held>,
}

/// An argument: `overrides[name]` when given, else the transform's attribute.
pub fn arg<'py>(
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(v) = over(o, name)? {
        return Ok(v);
    }
    op.getattr(name)
}

/// `overrides[name]` when given and not None.
pub fn over<'py>(
    o: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(o.map(|d| d.get_item(name))
        .transpose()?
        .flatten()
        .filter(|v| !v.is_none()))
}

fn names(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<String>>> {
    if v.is_none() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for x in v.try_iter()? {
        let x = x?;
        if x.is_instance_of::<PyString>() {
            out.push(x.extract()?);
        }
    }
    Ok(Some(out))
}

pub fn select(op: &Bound<'_, PyAny>) -> PyResult<Select> {
    Ok(Select {
        include: names(&op.getattr("include")?)?,
        exclude: names(&op.getattr("exclude")?)?,
    })
}

/// A value given once or per image name (a dict).
pub fn per_image<'py, T>(
    v: &Bound<'py, PyAny>,
    f: impl Fn(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<PerImage<T>> {
    match v.cast::<PyDict>() {
        Ok(d) => Ok(PerImage::By(
            d.iter()
                .map(|(k, x)| Ok((k.extract::<String>()?, f(&x)?)))
                .collect::<PyResult<_>>()?,
        )),
        Err(_) => Ok(PerImage::All(f(v)?)),
    }
}

pub fn masks(m: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Vec<(String, Array<'static>)>> {
    let d = m.cast::<PyDict>()?;
    d.iter()
        .map(|(k, t)| Ok((k.extract()?, borrow_tensor(&t, "mask", &mut plan.held)?)))
        .collect()
}

fn own_class_attr<'py>(op: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let d = op.get_type().getattr("__dict__")?;
    Ok(d.get_item(name).ok())
}

/// The probability gate of `op`, its draw keyed by `op.name` as the Python protocol keys it
/// (`Transform._plane_draw_probability`), so a subclass that renames itself draws the same
/// stream in a chain and on a direct call.
pub(super) fn gate(op: &Bound<'_, PyAny>) -> PyResult<Gate> {
    Ok(Gate {
        p: op.getattr("probability")?.extract()?,
        name: op.getattr("name")?.extract()?,
    })
}

fn python(op: &Bound<'_, PyAny>, plan: &mut Plan) -> Node {
    plan.python.push(op.clone().unbind());
    Node::Python {
        id: plan.python.len() as u32 - 1,
    }
}

/// `op`'s history templates, appended to `plan`; their index.
pub fn templates(op: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<u32> {
    let t = op.call_method0("_plane_templates")?.cast_into::<PyDict>()?;
    plan.templates.push(t.unbind());
    Ok(plan.templates.len() as u32 - 1)
}

/// The node of `op` (a member of a tree, or the transform being called).
pub fn node(op: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Node> {
    if !op.is_instance_of::<TransformCore>() || !op.getattr("keep")?.is_none() {
        return Ok(python(op, plan));
    }
    if own_class_attr(op, "_plane_compose")?.is_some() {
        let children = op
            .getattr("transforms")?
            .try_iter()?
            .map(|t| node(&t?, plan))
            .collect::<PyResult<_>>()?;
        return Ok(Node::Compose {
            gate: gate(op)?,
            children,
        });
    }
    if own_class_attr(op, "_plane_one_of")?.is_some() {
        let d = op.getattr("transforms_dict")?;
        let (mut children, mut weights) = (Vec::new(), Vec::new());
        for (t, w) in d.cast::<PyDict>()?.iter() {
            children.push(node(&t, plan)?);
            weights.push(w.extract::<f64>()?);
        }
        return Ok(Node::OneOf {
            gate: gate(op)?,
            children,
            weights,
        });
    }
    let Some(kind) = own_class_attr(op, "_plane_stage")? else {
        return Ok(python(op, plan));
    };
    let Some(stage) = stage_args::stage(&kind.extract::<String>()?, op, None, plan)? else {
        return Ok(python(op, plan));
    };
    let random = op.is_instance(
        &op.py()
            .import("spectramr.data.plane.transform")?
            .getattr("RandomTransform")?,
    )?;
    let records = !random
        && op.getattr("parse_input")?.is_truthy()?
        && op.getattr("_plane_records_history")?.is_truthy()?;
    let id = templates(op, plan)?;
    Ok(Node::Stage {
        gate: gate(op)?,
        stage,
        records,
        id,
    })
}
