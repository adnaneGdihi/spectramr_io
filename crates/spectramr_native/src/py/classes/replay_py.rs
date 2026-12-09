//! `replay=` of a stage call: `{op: {role: value}}`, the draws the caller injects, into the
//! scope's replay store. Injection is checked against the table of replayable draws.
//!
//! A value becomes a `Meta` without rounding: a float32/float64 tensor or array as its array, a
//! complex tensor as its complex128 `(..., 2)` pairs, any other tensor or array as its nested
//! list, an int outside `i64` as its decimal text, dicts, lists and tuples element by element.
//! Peak memory: one copy of each injected value.

use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::super::sample::subject::Meta;
use super::super::plane::err;
use super::meta_py::meta_in;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyTuple};

pub fn injected(replay: Option<&Bound<'_, PyDict>>) -> PyResult<Replay> {
    let mut store = Replay::new(REPLAYABLE);
    let Some(ops) = replay else { return Ok(store) };
    for (op, roles) in ops.iter() {
        let op: String = op.extract()?;
        let roles = roles.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(format!("replay[{op:?}] must be a dict of role to value"))
        })?;
        for (role, value) in roles.iter() {
            let role: String = role.extract()?;
            let value = value_of(&value).map_err(|e| {
                PyTypeError::new_err(format!("replay value {op}.{role}: {}", e.value(value.py())))
            })?;
            store.inject(&op, &role, value).map_err(|r| err(r.into()))?;
        }
    }
    Ok(store)
}

/// A tensor or array as the plain object `meta_in` reads exactly; anything else unchanged.
fn plain<'py>(v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = v.py();
    let torch = py.import("torch")?;
    if v.is_instance(&torch.getattr("Tensor")?)? {
        let t = v.call_method0("detach")?.call_method0("cpu")?;
        if t.call_method0("is_complex")?.is_truthy()? {
            let wide = t.call_method1("to", (torch.getattr("complex128")?,))?;
            let pairs = torch.call_method1("view_as_real", (wide,))?;
            return Ok(Some(pairs.call_method0("numpy")?));
        }
        let dtype = t.getattr("dtype")?;
        if dtype.eq(torch.getattr("float32")?)? || dtype.eq(torch.getattr("float64")?)? {
            return Ok(Some(t.call_method0("numpy")?));
        }
        return Ok(Some(t.call_method0("tolist")?));
    }
    let np = py.import("numpy")?;
    if v.is_instance(&np.getattr("ndarray")?)? {
        let kind: String = v.getattr("dtype")?.getattr("kind")?.extract()?;
        let size: usize = v.getattr("itemsize")?.extract()?;
        if kind != "f" || !(size == 4 || size == 8) {
            return Ok(Some(v.call_method0("tolist")?));
        }
    }
    Ok(None)
}

fn value_of(v: &Bound<'_, PyAny>) -> PyResult<Meta> {
    if let Some(p) = plain(v)? {
        if p.is_instance_of::<PyList>() || !p.hasattr("tolist")? {
            return value_of(&p);
        }
        return named(meta_in(&p, false)?);
    }
    if v.is_instance_of::<PyInt>() && !v.is_instance_of::<PyBool>() && v.extract::<i64>().is_err() {
        return Ok(Meta::Str(v.str()?.extract()?));
    }
    if let Ok(d) = v.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, x) in d.iter() {
            out.push((k.extract::<String>()?, value_of(&x)?));
        }
        return Ok(Meta::Map(out));
    }
    if let Ok(l) = v.cast::<PyList>() {
        return l
            .iter()
            .map(|x| value_of(&x))
            .collect::<PyResult<_>>()
            .map(Meta::List);
    }
    if let Ok(t) = v.cast::<PyTuple>() {
        return t
            .iter()
            .map(|x| value_of(&x))
            .collect::<PyResult<_>>()
            .map(Meta::List);
    }
    named(meta_in(v, false)?)
}

fn named(m: Option<Meta>) -> PyResult<Meta> {
    m.ok_or_else(|| PyTypeError::new_err("not a plain value"))
}
