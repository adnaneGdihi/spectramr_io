//! `collate_image` (strategies `image` and `slab`) and `collate_layout`: the dict walks of
//! `ImageCollateStrategy.collate` and `SlabCollateStrategy.collate` over the plans of
//! `collate::{image, slab}`; the layout covers `collate_sequence` too.
//! Keys whose items are one tensor in every sample (a kept dataset link) are stacked once and share
//! the batch tensor and padding record (`collate::linked`). Equivalence: bitwise with the owner
//! (tests/unit/data/plane/collation). Peak memory: the output tensors; items are borrowed views.

use super::super::collate::column::{fill_bytes, write};
use super::super::collate::image::{ImageOptions, KeyPlan, check_finite, plan_key, repeat_records};
use super::super::collate::slab::{self, Target};
use super::super::collate::{Strategy, non_empty, refuse_partial_keys};
use super::classes::tensor::torch;
use super::collate::{Src, all_written, emit, linked, shape_tuple};
use super::plane::{Params, err, threads_of};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

struct Entry<'py> {
    key: String,
    src: Src<'py>,
    plan: KeyPlan,
}

fn image_options(
    strategy: &str,
    p: &mut Params<'_, '_>,
) -> PyResult<(ImageOptions, Option<(bool, Target)>)> {
    let mode = p
        .opt::<String>("padding_mode")?
        .unwrap_or_else(|| "zeros".into());
    let value = p.opt::<f64>("padding_value")?.unwrap_or(0.0);
    let extent = p
        .opt::<String>("on_unequal_extent")?
        .unwrap_or_else(|| "pad".into());
    let mut o = ImageOptions::new(&mode, value, &extent).map_err(err)?;
    o.validate_nans = p.opt("validate_nans")?.unwrap_or(true);
    let slab = match strategy {
        "image" => {
            o.allow_variable_shapes = p.opt("allow_variable_shapes")?.unwrap_or(false);
            o.squeeze_depth_dim = p.opt("squeeze_depth_dim")?.unwrap_or(false);
            o.flatten_3d_to_2d = p.opt("flatten_3d_to_2d")?.unwrap_or(false);
            None
        }
        "slab" => {
            let target = p
                .opt::<String>("target_mode")?
                .unwrap_or_else(|| "middle".into());
            Some((
                p.opt("flat_input")?.unwrap_or(true),
                Target::parse(&target).map_err(err)?,
            ))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "{other:?} is not an image strategy"
            )));
        }
    };
    Ok((o, slab))
}

/// Plan every key; non-tensor keys and the `<key>_padding` / `<key>_shapes` records go into
/// `result` in the owner's order, tensor keys get a placeholder there.
fn plan_image<'py>(
    batch: &[Bound<'py, PyAny>],
    o: &ImageOptions,
    slab: Option<(bool, Target)>,
    result: &Bound<'py, PyDict>,
) -> PyResult<Vec<Entry<'py>>> {
    non_empty(batch.len()).map_err(err)?;
    let py = result.py();
    let dicts = batch
        .iter()
        .map(|b| b.cast::<PyDict>().map_err(PyErr::from))
        .collect::<PyResult<Vec<_>>>()?;
    let key_sets = dicts
        .iter()
        .map(|d| d.keys().extract::<Vec<String>>())
        .collect::<PyResult<Vec<_>>>()?;
    refuse_partial_keys(&key_sets).map_err(err)?;
    let mut entries = Vec::new();
    for key in &key_sets[0] {
        let column = dicts
            .iter()
            .map(|d| d.as_any().get_item(key))
            .collect::<PyResult<Vec<_>>>()?;
        let tensors = if column[0].hasattr("data")? && column[0].hasattr("affine")? {
            column
                .iter()
                .map(|c| c.getattr("data"))
                .collect::<PyResult<Vec<_>>>()?
        } else if column[0].is_instance(&torch(py)?.getattr("Tensor")?)? {
            column
        } else {
            result.set_item(key, PyList::new(py, column)?)?;
            continue;
        };
        let src = Src::of(&tensors, "a batch tensor")?;
        let plan = plan_key(key, &src.shapes(), o).map_err(err)?;
        match &plan {
            KeyPlan::Variable => {
                let shapes = tensors
                    .iter()
                    .map(|t| t.getattr("shape"))
                    .collect::<PyResult<Vec<_>>>()?;
                result.set_item(key, PyList::new(py, tensors)?)?;
                result.set_item(format!("{key}_shapes"), PyList::new(py, shapes)?)?;
                continue;
            }
            KeyPlan::Tensor {
                record: Some(r), ..
            } => {
                let rec = PyList::empty(py);
                for item in r {
                    match item {
                        Some(w) => rec.append(PyList::new(py, w)?)?,
                        None => rec.append(py.None())?,
                    }
                }
                result.set_item(format!("{key}_padding"), rec)?;
            }
            KeyPlan::Tensor { .. } => {}
        }
        result.set_item(key, py.None())?;
        entries.push(Entry {
            key: key.clone(),
            src,
            plan,
        });
    }
    let shapes: Vec<Vec<Vec<usize>>> = entries
        .iter()
        .map(|e| e.src.shapes().iter().map(|s| s.to_vec()).collect())
        .collect();
    let mut plans: Vec<KeyPlan> = entries.iter().map(|e| e.plan.clone()).collect();
    if o.flatten_3d_to_2d {
        repeat_records(&mut plans, &shapes, batch.len());
    }
    if let Some((flat, target)) = slab {
        let keys: Vec<String> = entries.iter().map(|e| e.key.clone()).collect();
        slab::apply(&keys, &mut plans, &shapes, flat, target);
    }
    for (e, p) in entries.iter_mut().zip(plans) {
        e.plan = p;
    }
    Ok(entries)
}

fn write_image<'py>(
    py: Python<'py>,
    entries: &[Entry<'py>],
    o: &ImageOptions,
    out: Option<&Bound<'py, PyDict>>,
    result: &Bound<'py, PyDict>,
    threads: usize,
) -> PyResult<()> {
    let keys: Vec<_> = (entries.iter())
        .map(|e| (e.key.as_str(), &e.src, &e.plan))
        .collect();
    let to = linked(&keys, out)?;
    if o.validate_nans {
        for (e, _) in entries.iter().zip(&to).filter(|(_, r)| r.is_none()) {
            let Some(dt) = e.src.dt else { continue };
            check_finite(&e.key, &e.plan, &e.src.bytes(), dt, o.value, threads).map_err(err)?;
        }
    }
    for (e, root) in entries.iter().zip(&to) {
        let KeyPlan::Tensor { col, .. } = &e.plan else {
            continue;
        };
        if let Some(r) = root {
            let root = &entries[*r].key;
            result.set_item(&e.key, result.get_item(root)?)?;
            if let Some(rec) = result.get_item(format!("{root}_padding"))? {
                result.set_item(format!("{}_padding", e.key), rec)?;
            }
            continue;
        }
        let fill = if col.has_fill() {
            fill_bytes(e.src.dtype()?, o.value).map_err(err)?
        } else {
            Vec::new()
        };
        let (items, shapes, size) = (e.src.bytes(), e.src.shapes(), e.src.itemsize());
        let t = emit(
            py,
            out,
            &e.key,
            &e.src.dtype,
            &col.out_shape(),
            &[&e.src],
            |dst| write(col, &items, &shapes, size, &fill, dst, threads),
        )?;
        result.set_item(&e.key, t)?;
    }
    let keys: Vec<String> = entries.iter().map(|e| e.key.clone()).collect();
    all_written(out, &keys)
}

/// `ImageCollateStrategy.collate` (`strategy="image"`) or `SlabCollateStrategy.collate`
/// (`"slab"`) of `batch` (dicts; items as tensors or images with `data` and `affine`).
#[pyfunction]
#[pyo3(signature = (strategy, batch, options=None, out=None, threads=None))]
fn collate_image<'py>(
    py: Python<'py>,
    strategy: &str,
    batch: Vec<Bound<'py, PyAny>>,
    options: Option<Bound<'py, PyDict>>,
    out: Option<Bound<'py, PyDict>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = Params::new(options.as_ref());
    let (o, slab) = image_options(strategy, &mut p)?;
    p.done()?;
    let result = PyDict::new(py);
    let entries = plan_image(&batch, &o, slab, &result)?;
    write_image(
        py,
        &entries,
        &o,
        out.as_ref(),
        &result,
        threads_of(threads)?,
    )?;
    Ok(result)
}

/// The `(shape, dtype)` of every tensor key `collate_image` / `collate_sequence` would write.
#[pyfunction]
#[pyo3(signature = (strategy, batch, options=None))]
fn collate_layout<'py>(
    py: Python<'py>,
    strategy: &str,
    batch: Vec<Bound<'py, PyAny>>,
    options: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = Params::new(options.as_ref());
    let layout = PyDict::new(py);
    if strategy == "sequence" {
        let (src, plan, _) = super::collate_sequence::sequence_plan(&batch, &mut p)?;
        p.done()?;
        let tm = torch(py)?;
        layout.set_item(
            "sequences",
            (shape_tuple(py, &plan.col.out_shape())?, &src.dtype),
        )?;
        layout.set_item(
            "attention_mask",
            (
                shape_tuple(py, &[batch.len(), plan.max_len])?,
                tm.getattr("bool")?,
            ),
        )?;
        layout.set_item(
            "lengths",
            (shape_tuple(py, &[batch.len()])?, tm.getattr("int64")?),
        )?;
        return Ok(layout);
    }
    let (o, slab) = image_options(strategy, &mut p)?;
    p.done()?;
    for e in plan_image(&batch, &o, slab, &PyDict::new(py))? {
        if let KeyPlan::Tensor { col, .. } = &e.plan {
            layout.set_item(&e.key, (shape_tuple(py, &col.out_shape())?, &e.src.dtype))?;
        }
    }
    Ok(layout)
}

/// Refuse unknown or invalid `options` of `strategy` (`image`, `slab`, `sequence`) at build.
#[pyfunction]
#[pyo3(signature = (strategy, options=None))]
fn collate_check_options(strategy: &str, options: Option<Bound<'_, PyDict>>) -> PyResult<()> {
    let mut p = Params::new(options.as_ref());
    if strategy == "sequence" {
        super::collate_sequence::sequence_options(&mut p)?;
    } else {
        image_options(strategy, &mut p)?;
    }
    p.done()
}

/// `CollateStrategyFactory.create`'s name check: `name` back, or the owner's ValueError.
#[pyfunction]
fn collate_strategy(name: &str) -> PyResult<&str> {
    Strategy::parse(name).map_err(err)?;
    Ok(name)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(collate_check_options, m)?)?;
    m.add_function(wrap_pyfunction!(collate_strategy, m)?)?;
    m.add_function(wrap_pyfunction!(collate_image, m)?)?;
    m.add_function(wrap_pyfunction!(collate_layout, m)?)
}
