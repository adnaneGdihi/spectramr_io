//! Python surface of the M4Raw file-name parser and split walker (`core/m4raw_split.rs`);
//! `spectramr_io.nex` keeps the owner's names as thin wrappers over these.

use super::plane::err;
use crate::core::m4raw_split::{SplitError, group_split, parse_file_id};
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;
use std::path::Path;

/// `(subject, contrast, repetition)` of `<patient>_<contrast><NN>`; empty when it does not parse.
#[pyfunction]
fn m4raw_parse_file_id(file_id: &str) -> (String, String, String) {
    let p = parse_file_id(file_id);
    (p.subject, p.contrast, p.repetition)
}

/// `[(subject, contrast, [file name])]` of the `*.h5` files directly in `src_dir`: groups by first
/// file name, names ascending by repetition. Raises `FileNotFoundError` when there is none and
/// `ValueError` for a name that does not parse or is an average.
#[pyfunction]
fn m4raw_group_split(
    py: Python<'_>,
    src_dir: &str,
) -> PyResult<Vec<(String, String, Vec<String>)>> {
    match py.detach(|| group_split(Path::new(src_dir))) {
        Ok(g) => Ok(g
            .into_iter()
            .map(|g| (g.subject, g.contrast, g.files))
            .collect()),
        Err(SplitError::NoFiles(d)) => Err(PyFileNotFoundError::new_err(format!(
            "No .h5 files directly in {d}"
        ))),
        Err(SplitError::Other(e)) => Err(err(e)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(m4raw_parse_file_id, m)?)?;
    m.add_function(wrap_pyfunction!(m4raw_group_split, m)?)?;
    Ok(())
}
