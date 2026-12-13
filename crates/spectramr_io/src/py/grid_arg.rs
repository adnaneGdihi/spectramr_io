//! A grid argument: SimpleITK's 18 floats (size, origin, spacing, direction), checked into the
//! kernels' `Grid`. Shared by the host resampler's binding and its CUDA binding.

use crate::kernels::interp::Grid;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn grid_of(name: &str, g: &[f64]) -> PyResult<Grid> {
    if g.len() != 18 {
        return Err(PyValueError::new_err(format!(
            "{name} must hold 18 floats (size, origin, spacing, direction)"
        )));
    }
    let mut size = [0usize; 3];
    for (s, &v) in size.iter_mut().zip(&g[..3]) {
        if !(v >= 0.0 && v.fract() == 0.0 && v < (1u64 << 40) as f64) {
            return Err(PyValueError::new_err(format!(
                "{name} size {:?} must be non-negative integers",
                &g[..3]
            )));
        }
        *s = v as usize;
    }
    let d = &g[9..18];
    Ok(Grid {
        size,
        origin: [g[3], g[4], g[5]],
        spacing: [g[6], g[7], g[8]],
        direction: [[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]],
    })
}
