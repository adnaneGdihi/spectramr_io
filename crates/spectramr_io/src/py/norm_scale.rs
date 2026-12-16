//! Python binding of the k-space scale of `kernels/norm` (`KSpaceNormalizationSpec.compute_scale`
//! by `scale_domain`), with the GIL released.

use super::super::kernels::norm::scale::{self, image_scale};
use super::super::transforms::project::kspace_scale::Domain;
use super::norm::{Pairs, magnitude};
use super::plane::{err, threads_of};
use numpy::{Complex32, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `KSpaceNormalizationSpec.compute_scale` by `domain`. `kspace`: the magnitude quantile, over
/// the centred `int(n cf)` patch of axes `channel_dim + 1, + 2` of `magnitude_shape` (default
/// `x.shape`) when `log_scaling` and `center_fraction`. `image`, `acs`, `acs_window`: `x` is
/// complex64 `(c, n, h, w)` (axes already moved); `acs` keeps the band on `h` when
/// `phase_encode_axis == -2`, else on `w`.
#[pyfunction]
#[pyo3(signature = (x, domain, percentile=0.99, eps=1e-8, pairs=None, magnitude_shape=None, channel_dim=0, center_fraction=None, log_scaling=false, phase_encode_axis=-1, threads=None))]
#[allow(clippy::too_many_arguments)]
fn kspace_scale(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    domain: &str,
    percentile: f64,
    eps: f64,
    pairs: Pairs,
    magnitude_shape: Option<Vec<usize>>,
    channel_dim: usize,
    center_fraction: Option<f64>,
    log_scaling: bool,
    phase_encode_axis: i64,
    threads: Option<usize>,
) -> PyResult<f32> {
    let t = threads_of(threads)?;
    let d = Domain::parse(domain, Some(phase_encode_axis)).map_err(err)?;
    if d == Domain::Kspace {
        let mag = magnitude(py, x, pairs, eps, t)?;
        let shape = magnitude_shape.unwrap_or(
            x.extract::<PyReadonlyArrayDyn<'_, f32>>()
                .map(|a| a.shape().to_vec())
                .or_else(|_| {
                    x.extract::<PyReadonlyArrayDyn<'_, Complex32>>()
                        .map(|a| a.shape().to_vec())
                })?,
        );
        let (cf, log) = (center_fraction, log_scaling);
        return py
            .detach(|| {
                scale::patch_scale(mag, &shape, channel_dim + 1, cf, log, percentile, eps, t)
            })
            .map_err(err);
    }
    let a: PyReadonlyArrayDyn<'_, Complex32> = x.extract()?;
    let s = a.shape().to_vec();
    if s.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "{domain} scale wants complex64 (c, n, h, w), got {s:?}"
        )));
    }
    let (c, n, h, w) = (s[0], s[1], s[2], s[3]);
    let cf = match d {
        Domain::Image => 0.0,
        _ => center_fraction
            .ok_or_else(|| PyValueError::new_err(format!("{domain} needs center_fraction")))?,
    };
    let keep = d.keep(h, w, cf);
    let k = super::c_slice("x", &a)?;
    py.detach(|| image_scale(k, c, n, h, w, &keep, percentile, eps, t))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kspace_scale, m)?)?;
    Ok(())
}
