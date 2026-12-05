//! The registry of stages: a plane transform object -> its `transforms::stage` node.
//!
//! A class opts in by naming its stage in its own `__dict__` (`_plane_stage = "Flip"`), so a
//! subclass, which may override any hook, runs as a Python step instead. A stock transform whose
//! arguments need Python per call (a `keep`, a callable or label-map mask, an axis named by
//! orientation) is also a Python step; its `apply_transform` passes those inputs to the same
//! stage (`overrides`). `Compose` and `OneOf` (exact classes) become tree nodes; anything else
//! callable is a Python step. Each stage node keeps the template its history entries are built
//! from: the transform's `_get_reproducing_arguments()` for its own entry, its base arguments
//! (`include`, `exclude`, `copy`) under a random transform's twin.

use super::super::super::sample::array::Array;
use super::super::super::transforms::stage::flip::{Flip, RandomFlip};
use super::super::super::transforms::stage::intensity::{Noise, RandomNoise, ZNormalization};
use super::super::super::transforms::stage::{Gate, Node, PerImage, Select, Stage};
use super::lift::borrow_tensor;
use super::transform::TransformCore;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

pub enum Template {
    Own(Py<PyDict>),
    Twin(Py<PyDict>),
}

/// A built tree: the node ids index `templates` (stages) and `python` (Python steps).
#[derive(Default)]
pub struct Plan {
    pub templates: Vec<Template>,
    pub python: Vec<Py<PyAny>>,
    /// Tensors that stage arguments (masks) borrow.
    pub held: Vec<Py<PyAny>>,
}

/// An argument: `overrides[name]` when given, else the transform's attribute.
fn arg<'py>(
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(v) = o.map(|d| d.get_item(name)).transpose()?.flatten() {
        return Ok(v);
    }
    op.getattr(name)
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

fn select(op: &Bound<'_, PyAny>) -> PyResult<Select> {
    Ok(Select {
        include: names(&op.getattr("include")?)?,
        exclude: names(&op.getattr("exclude")?)?,
    })
}

/// Integer axes, or None when one is named by orientation.
fn axes(v: &Bound<'_, PyAny>) -> PyResult<Option<Vec<usize>>> {
    let mut out = Vec::new();
    for a in v.try_iter()? {
        match a?.extract::<usize>() {
            Ok(i) => out.push(i),
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(out))
}

fn per_image<'py, T>(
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

fn range(v: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let (a, b): (f64, f64) = v.extract()?;
    Ok((a, b))
}

/// `int(v) & (2**64 - 1)`, as `Noise` turns a seed into the stream key.
fn seed(v: &Bound<'_, PyAny>) -> PyResult<u64> {
    let py = v.py();
    let i = py.import("builtins")?.getattr("int")?.call1((v,))?;
    i.bitand(u64::MAX)?.extract()
}

/// The stage `kind` names for `op`; None when this call needs Python (the transform then runs
/// as a Python step whose `apply_transform` gives the Python-derived inputs as `overrides`).
pub fn stage<'py>(
    kind: &str,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    plan: &mut Plan,
) -> PyResult<Option<Box<dyn Stage>>> {
    let record = op.getattr("parse_input")?.is_truthy()?;
    let s: Box<dyn Stage> = match kind {
        "Flip" => match axes(&arg(op, o, "axes")?)? {
            Some(axes) => Box::new(Flip {
                axes,
                select: select(op)?,
            }),
            None => return Ok(None),
        },
        "RandomFlip" => match axes(&arg(op, o, "axes")?)? {
            Some(axes) => Box::new(RandomFlip {
                axes,
                flip_probability: op.getattr("flip_probability")?.extract()?,
                select: select(op)?,
                record,
            }),
            None => return Ok(None),
        },
        "ZNormalization" => {
            let masks = match o.map(|d| d.get_item("masks")).transpose()?.flatten() {
                Some(m) if !m.is_none() => Some(masks(&m, plan)?),
                _ if !op.getattr("masking_method")?.is_none() => return Ok(None),
                _ => None,
            };
            Box::new(ZNormalization {
                select: select(op)?,
                masks,
            })
        }
        "Noise" => Box::new(Noise {
            mean: per_image(&op.getattr("noise_mean")?, |v| v.extract())?,
            std: per_image(&op.getattr("noise_std")?, |v| v.extract())?,
            seed: per_image(&op.getattr("seed")?, seed)?,
            invert: op.getattr("invert_transform")?.is_truthy()?,
            select: select(op)?,
        }),
        "RandomNoise" => Box::new(RandomNoise {
            mean_range: range(&op.getattr("mean_range")?)?,
            std_range: range(&op.getattr("std_range")?)?,
            select: select(op)?,
            record,
        }),
        other => {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "no plane stage is registered as {other:?}"
            )));
        }
    };
    Ok(Some(s))
}

fn masks(m: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Vec<(String, Array<'static>)>> {
    let d = m.cast::<PyDict>()?;
    d.iter()
        .map(|(k, t)| Ok((k.extract()?, borrow_tensor(&t, "mask", &mut plan.held)?)))
        .collect()
}

fn own_class_attr<'py>(op: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let d = op.get_type().getattr("__dict__")?;
    Ok(d.get_item(name).ok())
}

fn gate(op: &Bound<'_, PyAny>) -> PyResult<Gate> {
    Ok(Gate {
        p: op.getattr("probability")?.extract()?,
        name: op.get_type().name()?.to_string(),
    })
}

fn python(op: &Bound<'_, PyAny>, plan: &mut Plan) -> Node {
    plan.python.push(op.clone().unbind());
    Node::Python {
        id: plan.python.len() as u32 - 1,
    }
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
        let d = d.cast::<PyDict>()?;
        let mut children = Vec::new();
        let mut weights = Vec::new();
        for (t, w) in d.iter() {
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
    let Some(stage) = stage(&kind.extract::<String>()?, op, None, plan)? else {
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
    let template = if random {
        let d = PyDict::new(op.py());
        for k in ["include", "exclude", "copy"] {
            d.set_item(k, op.getattr(k)?)?;
        }
        Template::Twin(d.unbind())
    } else {
        Template::Own(
            op.call_method0("_get_reproducing_arguments")?
                .cast_into::<PyDict>()?
                .unbind(),
        )
    };
    plan.templates.push(template);
    Ok(Node::Stage {
        gate: gate(op)?,
        stage,
        records,
        id: plan.templates.len() as u32 - 1,
    })
}
