//! The float an intensity operation computes in, for a tensor's bytes and torch dtype name: a
//! shim over `transforms::promote::working`, the one owner of the promotion rules.

use super::super::super::core::dtype::DType;
use super::super::super::transforms::promote;
pub use super::super::super::transforms::promote::Work;
use super::super::plane::err;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// The voxels `bytes` of torch dtype `name` as the float the operation computes in.
pub fn working<'a>(name: &str, bytes: &'a [u8], keep_f64: bool) -> PyResult<Work<'a>> {
    let dt = DType::from_torch_name(name).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "the plane's intensity operations take real data, got {name}"
        ))
    })?;
    promote::working(dt, bytes, keep_f64).map_err(err)
}
