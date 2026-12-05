//! `collate_sequence`: the walk of `SequenceCollateStrategy.collate` over `collate::sequence`.
//! Equivalence: bitwise with the owner (tests/unit/data/plane/collation). Peak memory: the output
//! tensors; items are borrowed views.

use super::super::collate::column::{fill_bytes, prefix_mask, write};
use super::super::collate::non_empty;
use super::super::collate::sequence::{SequenceOptions, SequencePlan, plan as seq_plan};
use super::classes::tensor::torch;
use super::collate::{Src, all_written, emit};
use super::plane::{Params, err, threads_of};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn sequence_options(p: &mut Params<'_, '_>) -> PyResult<SequenceOptions> {
    let mode = p
        .opt::<String>("padding_mode")?
        .unwrap_or_else(|| "zeros".into());
    let pad = p.opt::<i64>("pad_token_id")?.unwrap_or(0);
    SequenceOptions::new(&mode, p.opt("max_length")?, pad).map_err(err)
}

pub fn sequence_plan<'py>(
    batch: &[Bound<'py, PyAny>],
    p: &mut Params<'_, 'py>,
) -> PyResult<(Src<'py>, SequencePlan, i64)> {
    let o = sequence_options(p)?;
    let pad = o.pad_token_id;
    non_empty(batch.len()).map_err(err)?;
    let seqs = batch
        .iter()
        .map(|b| b.get_item("sequence"))
        .collect::<PyResult<Vec<_>>>()?;
    let src = Src::of(&seqs, "a sequence")?;
    let plan = seq_plan(&src.shapes(), &o).map_err(err)?;
    Ok((src, plan, pad))
}

/// `SequenceCollateStrategy.collate`: `sequences`, `attention_mask` (bool) and `lengths` (int64).
#[pyfunction]
#[pyo3(signature = (batch, options=None, out=None, threads=None))]
fn collate_sequence<'py>(
    py: Python<'py>,
    batch: Vec<Bound<'py, PyAny>>,
    options: Option<Bound<'py, PyDict>>,
    out: Option<Bound<'py, PyDict>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = Params::new(options.as_ref());
    let (src, plan, pad) = sequence_plan(&batch, &mut p)?;
    p.done()?;
    let t = threads_of(threads)?;
    let (out, n) = (out.as_ref(), batch.len());
    let fill = if plan.col.has_fill() {
        fill_bytes(src.dtype()?, pad as f64).map_err(err)?
    } else {
        Vec::new()
    };
    let (items, shapes, size) = (src.bytes(), src.shapes(), src.itemsize());
    let result = PyDict::new(py);
    let seqs = emit(
        py,
        out,
        "sequences",
        &src.dtype,
        &plan.col.out_shape(),
        &[&src],
        |dst| write(&plan.col, &items, &shapes, size, &fill, dst, t),
    )?;
    result.set_item("sequences", seqs)?;
    let tm = torch(py)?;
    let mask = emit(
        py,
        out,
        "attention_mask",
        &tm.getattr("bool")?,
        &[n, plan.max_len],
        &[&src],
        |dst| prefix_mask(&plan.kept, plan.max_len, dst),
    )?;
    result.set_item("attention_mask", mask)?;
    let lengths: Vec<i64> = plan.lengths.iter().map(|&l| l as i64).collect();
    let lens = emit(
        py,
        out,
        "lengths",
        &tm.getattr("int64")?,
        &[n],
        &[&src],
        |dst| {
            dst.copy_from_slice(super::super::core::reader::as_bytes(&lengths));
            Ok(())
        },
    )?;
    result.set_item("lengths", lens)?;
    all_written(
        out,
        &[
            "sequences".into(),
            "attention_mask".into(),
            "lengths".into(),
        ],
    )?;
    Ok(result)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(collate_sequence, m)?)
}
