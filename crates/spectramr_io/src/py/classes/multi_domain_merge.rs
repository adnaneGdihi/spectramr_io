//! `domain_labelled`'s step: the source batch and the target batch concatenated along dim 0 into
//! one flat batch, plus `domain_label` (`float32`, 1.0 per source sample, 0.0 per target sample).
//! The walk is `DomainLabelledBalancer._merge` / `_concat_batches` and its refusals, message for
//! message. Every tensor is joined by `torch.cat`, so the result is bitwise the owner's and runs
//! where the tensors live (ATen's CPU or CUDA kernel); the label is built on the host as the owner
//! does, one `torch.full` per domain.

use super::tensor::torch;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

static MAPPING: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// `collections.abc.Mapping`, looked up once.
pub fn mapping(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    MAPPING
        .get_or_try_init(py, || {
            py.import("collections.abc")?
                .getattr("Mapping")
                .map(Bound::unbind)
        })
        .map(|m| m.bind(py))
}

/// The batch dimension of the first tensor found in a collated batch (`_leading_size`).
fn leading_size(py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if batch.is_instance(&torch(py)?.getattr("Tensor")?)? {
        if batch.call_method0("dim")?.extract::<i64>()? > 0 {
            return Ok(Some(batch.getattr("shape")?.get_item(0)?.extract()?));
        }
        return Ok(None);
    }
    if batch.is_instance(mapping(py)?)? {
        for value in batch.call_method0("values")?.try_iter()? {
            if let Some(size) = leading_size(py, &value?)? {
                return Ok(Some(size));
            }
        }
    }
    Ok(None)
}

fn builtin<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("builtins")?.getattr(name)
}

/// `_concat_batches`: tensors by `torch.cat`, lists and tuples chained, mappings key by key.
fn concat<'py>(
    py: Python<'py>,
    batches: &[Bound<'py, PyAny>],
    path: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let first = &batches[0];
    if first.is_instance(mapping(py)?)? {
        let set = builtin(py, "set")?;
        let sorted = builtin(py, "sorted")?;
        let keys = set.call1((first,))?;
        for other in &batches[1..] {
            if !other.is_instance(mapping(py)?)? || !set.call1((other,))?.eq(&keys)? {
                let theirs = if other.is_instance(mapping(py)?)? {
                    sorted.call1((other,))?.str()?.to_string()
                } else {
                    other.get_type().name()?.to_string()
                };
                return Err(PyValueError::new_err(format!(
                    "DomainLabelledBalancer: domain batches disagree at '{}': {} vs {theirs}. \
                     Every domain must emit the same keys.",
                    if path.is_empty() { "<root>" } else { path },
                    sorted.call1((&keys,))?.str()?
                )));
            }
        }
        let out = PyDict::new(py);
        for k in first.try_iter()? {
            let k = k?;
            let column = batches
                .iter()
                .map(|b| b.get_item(&k))
                .collect::<PyResult<Vec<_>>>()?;
            let at = format!("{path}.{}", k.str()?);
            out.set_item(&k, concat(py, &column, at.trim_start_matches('.'))?)?;
        }
        return Ok(out.into_any());
    }
    if first.is_instance(&torch(py)?.getattr("Tensor")?)? {
        let kwargs = PyDict::new(py);
        kwargs.set_item("dim", 0)?;
        let list = PyList::new(py, batches)?;
        return torch(py)?.getattr("cat")?.call((list,), Some(&kwargs));
    }
    if first.is_instance_of::<PyList>() || first.is_instance_of::<PyTuple>() {
        let out = PyList::empty(py);
        for b in batches {
            for item in b.try_iter()? {
                out.append(item?)?;
            }
        }
        return Ok(out.into_any());
    }
    Err(PyTypeError::new_err(format!(
        "DomainLabelledBalancer: cannot concatenate '{path}' of type {}; expected a tensor, list \
         or mapping.",
        first.get_type().name()?
    )))
}

/// `DomainLabelledBalancer._merge(source_batch, target_batch)`.
pub fn merge<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let map = mapping(py)?;
    if !source.is_instance(map)? || !target.is_instance(map)? {
        return Err(PyTypeError::new_err(
            "DomainLabelledBalancer needs dict batches from both loaders.",
        ));
    }
    if source.contains("domain_label")? || target.contains("domain_label")? {
        return Err(PyValueError::new_err(
            "DomainLabelledBalancer: a loader already emits 'domain_label'.",
        ));
    }
    let (Some(n_source), Some(n_target)) = (leading_size(py, source)?, leading_size(py, target)?)
    else {
        return Err(PyValueError::new_err(
            "DomainLabelledBalancer: a domain batch carries no batched tensor.",
        ));
    };
    let merged = concat(py, &[source.clone(), target.clone()], "")?;
    let t = torch(py)?;
    let full = t.getattr("full")?;
    let label = t.getattr("cat")?.call1((PyTuple::new(
        py,
        [
            full.call1(((n_source,), 1.0_f64))?,
            full.call1(((n_target,), 0.0_f64))?,
        ],
    )?,))?;
    merged.set_item("domain_label", label)?;
    Ok(merged)
}
