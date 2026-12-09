//! The dispatch of stages, by the `StageKind` of `transforms/stage_kinds.rs`: a stock plane
//! transform's attributes (or the `overrides` its Python `apply_transform` derived) -> its
//! `transforms::stage`. None means the call needs Python inputs
//! the transform must derive itself (it then runs as a Python step). The intensity operations
//! are here. Each argument is read the way the
//! operation's Python `apply_transform` read it (`int(...)`, `float(...)`, `to_tuple`).
//! Peak memory: the stage arguments (mask tensors are borrowed, not copied).

use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Res, Spec, Ty, unknown_option};
use super::super::super::sample::subject::Meta;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{Built, Source, row};
use super::super::plane::err;
use super::core_handles::handle_of;
use super::lift_entries::borrow_tensor;
use super::meta_py::meta_in;
use super::stage_args_project as project;
use super::stages::{Plan, masks};
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `meta_in`, keeping a tuple a tuple so a message prints it as the owner does.
fn meta_of(v: &Bound<'_, PyAny>) -> PyResult<Option<Meta>> {
    let parts = |it: Vec<Bound<'_, PyAny>>| -> PyResult<Vec<Meta>> {
        it.iter()
            .map(|x| meta_of(x)?.ok_or_else(|| PyTypeError::new_err("an entry has no plane form")))
            .collect()
    };
    if let Ok(t) = v.cast::<pyo3::types::PyTuple>() {
        return Ok(Some(Meta::Tuple(parts(t.iter().collect())?)));
    }
    if let Ok(l) = v.cast::<pyo3::types::PyList>() {
        return Ok(Some(Meta::List(parts(l.iter().collect())?)));
    }
    meta_in(v, false)
}

fn meta_pair(k: &str, v: &Bound<'_, PyAny>) -> PyResult<Meta> {
    let named = |e: PyErr| PyTypeError::new_err(format!("option {k}: {}", e.value(v.py())));
    meta_of(v)
        .map_err(named)?
        .ok_or_else(|| PyTypeError::new_err(format!("option {k}: no plane form")))
}

/// The options of a build as `Meta`; a value with no `Meta` form is refused by its option name.
pub fn given_of(d: &Bound<'_, PyDict>) -> PyResult<Vec<(String, Meta)>> {
    d.iter()
        .map(|(k, v)| {
            let k = k.extract::<String>()?;
            let m = meta_pair(&k, &v)?;
            Ok((k, m))
        })
        .collect()
}

/// A call's values and its resources.
type Split = (Vec<(String, Meta)>, Vec<(String, Res)>);

type Pairs<'py> = Vec<(String, Bound<'py, PyAny>)>;

fn pairs_of<'py>(d: Option<&Bound<'py, PyDict>>) -> PyResult<Pairs<'py>> {
    d.map_or(Ok(Vec::new()), |d| {
        d.iter().map(|(k, v)| Ok((k.extract()?, v))).collect()
    })
}

/// `over`'s pairs replace `base`'s of the same name.
fn merged<'py>(mut base: Pairs<'py>, over: Pairs<'py>) -> Pairs<'py> {
    for (k, v) in over {
        match base.iter_mut().find(|(n, _)| *n == k) {
            Some(slot) => slot.1 = v,
            None => base.push((k, v)),
        }
    }
    base
}

/// A tensor resource of option `k`; a value that is no tensor is refused by the option's name.
fn array_res(k: &str, v: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Res> {
    Ok(Res::Array(borrow_tensor(v, k, &mut plan.held)?))
}

fn arrays_res(k: &str, v: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Res> {
    let named = |e: PyErr| PyTypeError::new_err(format!("option {k}: {}", e.value(v.py())));
    Ok(Res::Arrays(masks(v, plan).map_err(named)?))
}

/// The ordered tensors of option `k`, each item named `k[i]` when it is no tensor.
fn array_list_res(k: &str, v: &Bound<'_, PyAny>, plan: &mut Plan) -> PyResult<Res> {
    let items = v
        .try_iter()
        .map_err(|e| PyTypeError::new_err(format!("option {k}: {}", e.value(v.py()))))?;
    let mut out = Vec::new();
    for (i, t) in items.enumerate() {
        out.push(borrow_tensor(&t?, &format!("{k}[{i}]"), &mut plan.held)?);
    }
    Ok(Res::ArrayList(out))
}

/// Splits a call's pairs by the type its spec gives each option: values to `Meta`, resources to
/// `Res`. A resource option given as None is absent.
fn split(spec: &'static Spec, pairs: Pairs<'_>, plan: &mut Plan) -> PyResult<Split> {
    let (mut given, mut res) = (Vec::new(), Vec::new());
    for (k, v) in pairs {
        match spec.options.iter().find(|o| o.name == k).map(|o| o.ty) {
            Some(Ty::Array) if !v.is_none() => res.push((k.clone(), array_res(&k, &v, plan)?)),
            Some(Ty::Arrays) if !v.is_none() => res.push((k.clone(), arrays_res(&k, &v, plan)?)),
            Some(Ty::ArrayList) if !v.is_none() => {
                res.push((k.clone(), array_list_res(&k, &v, plan)?));
            }
            Some(Ty::Array | Ty::Arrays | Ty::ArrayList) => {}
            Some(Ty::Core) if v.is_none() => {}
            Some(Ty::Core) => {
                if let Some(h) = handle_of(&k, &v)? {
                    res.push((k.clone(), Res::Core(h)));
                }
            }
            _ => {
                let m = meta_pair(&k, &v)?;
                given.push((k, m));
            }
        }
    }
    Ok((given, res))
}

/// The stage a row with a `build` makes, its options read from the source the row names.
fn built(
    kind: &str,
    b: &Built,
    op: &Bound<'_, PyAny>,
    o: Option<&Bound<'_, PyDict>>,
    plan: &mut Plan,
) -> PyResult<Option<Box<dyn Stage>>> {
    let pairs = match b.from {
        Source::OpOnly => {
            if let Some((k, _)) = pairs_of(o)?.first() {
                return Err(err(unknown_option(kind, k, &[]).into()));
            }
            pairs_of(Some(op.call_method0("_plane_options")?.cast::<PyDict>()?))?
        }
        Source::Nothing => pairs_of(o)?,
        Source::Overrides => {
            let first = b
                .spec
                .options
                .iter()
                .find(|o| o.required)
                .map_or("", |o| o.name);
            pairs_of(Some(
                o.ok_or_else(|| PyKeyError::new_err(first.to_owned()))?,
            ))?
        }
        Source::Op => {
            let call = pairs_of(o)?;
            b.refuse_call_values(call.iter().map(|(k, _)| k.as_str()))
                .map_err(|r| err(r.into()))?;
            pairs_of(Some(op.call_method0("_plane_options")?.cast::<PyDict>()?))?
        }
        Source::OpAndOverrides => merged(
            pairs_of(Some(op.call_method0("_plane_options")?.cast::<PyDict>()?))?,
            pairs_of(o)?,
        ),
    };
    let (given, res) = split(b.spec, pairs, plan)?;
    let args = Args::with_resources(b.spec, &given, &res).map_err(|r| err(r.into()))?;
    let stage = match (b.make)(&args) {
        Ok(stage) => stage,
        Err(Refusal::NeedsPython { .. }) => return Ok(None),
        Err(r) => return Err(err(r.into())),
    };
    args.finish().map_err(|r| err(r.into()))?;
    Ok(Some(stage))
}

/// The stage `kind` names for `op`; None when this call needs Python inputs.
pub fn stage<'py>(
    kind: &str,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    plan: &mut Plan,
) -> PyResult<Option<Box<dyn Stage>>> {
    let Some(r) = row(kind) else {
        return Err(PyKeyError::new_err(format!(
            "no plane stage is registered as {kind:?}"
        )));
    };
    if let Some(b) = &r.build {
        return built(kind, b, op, o, plan);
    }
    project::stage(kind, r.kind, op, o, plan).map(Some)
}
