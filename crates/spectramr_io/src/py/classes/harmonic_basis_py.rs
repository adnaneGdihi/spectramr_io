//! The Python surface of `transforms::project::harmonic_basis`: one degree block of
//! `HardwareUnwarp`'s basis, which its shell passes to the stage as the block's polynomials.
//! Peak memory: the block's gradient matrix.

use super::super::super::transforms::project::harmonic_basis::block_poly;
use super::super::plane::err;
use pyo3::prelude::*;

/// The orthonormalised polynomial coefficients `[n_fields * n_mono]` (row-major) of one degree
/// block, from its monomial exponents and `harmonic_coefficients` rows (row-major) on
/// `ball_points(n_per_axis, radius)`.
#[pyfunction]
fn plane_harmonic_block(
    n_per_axis: usize,
    radius: f64,
    exps: Vec<[u32; 3]>,
    harmonic: Vec<f64>,
) -> PyResult<Vec<f64>> {
    block_poly(n_per_axis, radius, &exps, &harmonic).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_harmonic_block, m)?)
}
