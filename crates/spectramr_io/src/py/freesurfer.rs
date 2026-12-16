//! Python shim of `core/freesurfer.rs`: nibabel's `freesurfer.read_morph_data` as float32.

use super::core::freesurfer;
use super::read::to_py;
use numpy::PyArray1;
use pyo3::prelude::*;
use std::path::PathBuf;

/// The per-vertex values of a FreeSurfer morphometry file (`lh.curv`, `lh.thickness`, ...).
#[pyfunction]
fn read_morph_data(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArray1<f32>>> {
    let values = py
        .detach(|| freesurfer::read_morph_data(&path))
        .map_err(|e| to_py("freesurfer", e))?;
    Ok(PyArray1::from_vec(py, values))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_morph_data, m)?)
}
