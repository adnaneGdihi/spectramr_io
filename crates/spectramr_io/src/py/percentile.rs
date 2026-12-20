//! Python bindings of numpy's linear percentile (`kernels/select/quantile.rs`): the host values
//! (`percentile_numpy`, as `RescaleIntensity` calls `np.percentile`) and the index plan
//! (`percentile_plan`) that the CUDA path of `spectramr_io.quantiles` gathers from a device sort,
//! so both backends take numpy's ranks and weights from one owner.

use super::super::kernels::math::Real;
use super::super::kernels::select::{self, Ordered};
use super::plane::{dispatch, dtype_name, err};
use numpy::{Element, PyReadonlyArrayDyn};
use pyo3::prelude::*;

fn percentile_t<T: Real + Ordered + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    p: &[f64],
) -> PyResult<Vec<f64>> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let s = super::c_slice("x", &a)?;
    py.detach(|| {
        let mut out = vec![0.0; p.len()];
        select::percentile_numpy(s, p, &mut out).map(|_| out)
    })
    .map_err(err)
}

/// `np.percentile(x, tuple(percentiles))` (linear, float64 results), as `RescaleIntensity` calls it.
#[pyfunction]
fn percentile_numpy(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    percentiles: Vec<f64>,
) -> PyResult<Vec<f64>> {
    let d = dtype_name("x", x)?;
    dispatch!(d, "percentile_numpy", |T| percentile_t::<T>(py, x, &percentiles), [
        f32 => "float32", f64 => "float64",
    ])
}

/// numpy's linear plan over `n` values: per percentile `(previous, next, gamma)`, the two
/// order-statistic indices and the weight `percentile_numpy` interpolates with.
#[pyfunction]
fn percentile_plan(n: usize, percentiles: Vec<f64>) -> PyResult<Vec<(usize, usize, f64)>> {
    select::quantile::percentile_plan(n, &percentiles).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(percentile_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(percentile_plan, m)?)
}
