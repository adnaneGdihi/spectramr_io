//! `dataset_defer_coil_head`: a dataset index without its coil head, and the stage to run in its
//! place (`plan::heads_deferred`).

use super::super::datasets::index::Index;
use super::super::plan::heads;
use super::super::plan::heads_deferred::DEFERRED;
use super::super::sample::Meta;
use super::classes::meta_py::{As, meta_out};
use super::datasets::DatasetIndex;
use super::plane::err;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The index without its head, the head's stage name and its options.
type Left<'py> = (DatasetIndex, &'static str, Bound<'py, PyDict>);

/// `index` with its coil head left out: `(index, stage, options)`, the items holding every coil
/// and `stage` under `options` giving the items `index` serves. None when no coil head changes
/// them; `NotImplementedError` when something reads the combined item. No file is read.
#[pyfunction]
fn dataset_defer_coil_head<'py>(
    py: Python<'py>,
    index: &DatasetIndex,
) -> PyResult<Option<Left<'py>>> {
    let own = index.index();
    let Some(tail) = heads::coil_tail(&own.family, &own.options).map_err(err)? else {
        return Ok(None);
    };
    let mut options = own.options.clone();
    options.push((DEFERRED.to_owned(), Meta::Bool(true)));
    let raw = DatasetIndex::of(Index {
        family: own.family.clone(),
        options,
        entries: own.entries.clone(),
    })?;
    let given = PyDict::new(py);
    for (name, value) in &tail.options {
        given.set_item(name, meta_out(py, value, As::Python)?)?;
    }
    Ok(Some((raw, tail.stage, given)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dataset_defer_coil_head, m)?)
}
