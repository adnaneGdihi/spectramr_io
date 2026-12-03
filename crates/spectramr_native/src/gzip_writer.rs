//! Fast gzip encoding for the NIfTI writer (filled in by the writers task).

use pyo3::prelude::*;

pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
