//! The leaves the Python strategies call: the physics tensor rule, the graph collate's flat
//! arrays, and the batch-exit precision check.
//! Equivalence: bitwise with the owner (tests/unit/data/plane/collation). Peak memory: the output
//! tensors; items are borrowed views.

use super::super::collate::column::{Column, prefix_mask, write};
use super::super::collate::{graph, guard, physics};
use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::kernels::math::stack::{Stacked, stackable};
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::classes::tensor::torch;
use super::collate::{Src, all_written, emit};
use super::plane::{err, threads_of};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `PhysicsCollateStrategy`'s tensors of one field: `(stacked, mask)`; the mask (bool) only
/// when the items were padded and `with_mask` (the dict path) asks for it. `out` may name
/// `"value"` and `"mask"`.
#[pyfunction]
#[pyo3(signature = (tensors, with_mask, out=None, threads=None))]
fn collate_physics_column<'py>(
    py: Python<'py>,
    tensors: Vec<Bound<'py, PyAny>>,
    with_mask: bool,
    out: Option<Bound<'py, PyDict>>,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err(
            "stack expects a non-empty list of tensors",
        ));
    }
    let t = threads_of(threads)?;
    let src = Src::of(&tensors, "a batch tensor")?;
    let plan = physics::plan(&src.shapes()).map_err(err)?;
    let fill = match plan.mask {
        Some(_) => super::super::collate::column::fill_bytes(src.dtype()?, 0.0).map_err(err)?,
        None => Vec::new(),
    };
    let (items, shapes, size, out) = (src.bytes(), src.shapes(), src.itemsize(), out.as_ref());
    let value = emit(
        py,
        out,
        "value",
        &src.dtype,
        &plan.col.out_shape(),
        &[&src],
        |dst| write(&plan.col, &items, &shapes, size, &fill, dst, t),
    )?;
    let mut written = vec!["value".to_owned()];
    let mask = match (&plan.mask, with_mask) {
        (Some((valid, len)), true) => {
            written.push("mask".into());
            let shape = [valid.len(), *len];
            let b = torch(py)?.getattr("bool")?;
            Some(emit(py, out, "mask", &b, &shape, &[&src], |dst| {
                prefix_mask(valid, *len, dst)
            })?)
        }
        _ => None,
    };
    all_written(out, &written)?;
    Ok((value, mask))
}

/// One PyG attribute: `torch.cat(values, cat_dim)` (a stack for `cat_dim=None`), each graph's
/// cumulated `__inc__` in `incs` added when the last is not 0 (int64 only).
#[pyfunction]
#[pyo3(signature = (values, cat_dim, incs))]
fn graph_cat<'py>(
    py: Python<'py>,
    values: Vec<Bound<'py, PyAny>>,
    cat_dim: Option<usize>,
    incs: Vec<i64>,
) -> PyResult<Bound<'py, PyAny>> {
    if values.is_empty() {
        return Err(PyValueError::new_err(
            "graph_cat expects a non-empty list of tensors",
        ));
    }
    let src = Src::of(&values, "a graph attribute")?;
    let shapes = src.shapes();
    let add = incs.last().is_some_and(|&i| i != 0);
    if add && src.dt != Some(DType::I64) {
        return Err(err(Error::Unsupported(format!(
            "incrementing a {} attribute is not collated natively (int64 only)",
            src.dtype
        ))));
    }
    let items = src.bytes();
    let stack = cat_dim.is_none() || shapes[0].is_empty();
    let (shape, dim) = if stack {
        stackable(Stacked::Tensors, &[], &shapes).map_err(err)?;
        (Column::stacked(values.len(), shapes[0]).out_shape(), 0)
    } else {
        let d = cat_dim.unwrap_or(0);
        (graph::cat_shape(&shapes, d).map_err(err)?, d)
    };
    let cat_shapes: Vec<Vec<usize>> = shapes
        .iter()
        .map(|s| {
            if stack {
                std::iter::once(1).chain(s.iter().copied()).collect()
            } else {
                s.to_vec()
            }
        })
        .collect();
    let refs: Vec<&[usize]> = cat_shapes.iter().map(Vec::as_slice).collect();
    emit(py, None, "", &src.dtype, &shape, &[&src], |dst| {
        graph::cat_into(&items, &refs, dim, dst)?;
        if add {
            // SAFETY: int64 elements; torch's allocation is 8-byte aligned (checked below).
            let (pre, ints, post) = unsafe { dst.align_to_mut::<i64>() };
            if !pre.is_empty() || !post.is_empty() {
                return Err(Error::Value(
                    "an int64 output that is not 8-byte aligned".into(),
                ));
            }
            graph::offset(ints, &refs, dim, &incs)?;
        }
        Ok(())
    })
}

/// PyG's `batch` vector: graph `g` written `counts[g]` times (int64).
#[pyfunction]
fn graph_batch_vector<'py>(py: Python<'py>, counts: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
    let total: usize = counts.iter().sum();
    let dtype = torch(py)?.getattr("int64")?;
    super::classes::tensor::alloc(py, &dtype, &[total], |dst| {
        // SAFETY: as in `graph_cat`.
        let (pre, ints, post) = unsafe { dst.align_to_mut::<i64>() };
        if !pre.is_empty() || !post.is_empty() {
            return Err(Error::Value(
                "an int64 output that is not 8-byte aligned".into(),
            ));
        }
        graph::batch_vector(&counts, ints)
    })
}

/// `check_batch_precision`: `entries` are `(key, str(tensor.dtype))` of the tensors found
/// under the checked keys; raises the owner's TypeError.
#[pyfunction]
#[pyo3(signature = (mode, entries, compute=None))]
fn collate_check_precision(
    mode: &str,
    entries: Vec<(String, String)>,
    compute: Option<&str>,
) -> PyResult<()> {
    let dt = |n: &str| {
        DType::from_torch_name(n)
            .ok_or_else(|| PyValueError::new_err(format!("unknown dtype {n:?}")))
    };
    let compute = compute.map(dt).transpose()?;
    let plan = PrecisionPlan::new(Mode::parse(mode).map_err(err)?, compute).map_err(err)?;
    let typed = entries
        .iter()
        .map(|(k, d)| Ok((k.as_str(), dt(d)?)))
        .collect::<PyResult<Vec<_>>>()?;
    guard::check_batch(&plan, &typed).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("COLLATE_CHECKED_KEYS", guard::CHECKED_KEYS.to_vec())?;
    m.add_function(wrap_pyfunction!(collate_physics_column, m)?)?;
    m.add_function(wrap_pyfunction!(graph_cat, m)?)?;
    m.add_function(wrap_pyfunction!(graph_batch_vector, m)?)?;
    m.add_function(wrap_pyfunction!(collate_check_precision, m)?)
}
