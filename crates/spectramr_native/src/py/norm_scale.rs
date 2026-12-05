//! Python binding of the k-space scale of `kernels/norm` (`KSpaceNormalizationSpec.compute_scale`
//! by `scale_domain`), with the GIL released.

use super::super::kernels::norm::scale::{Keep, image_scale};
use super::super::kernels::norm::{self, stats};
use super::super::masks::rules::{AcsRule, acs_lines, acs_window};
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
    if domain == "kspace" {
        let mag = magnitude(py, x, pairs, eps, t)?;
        let shape = magnitude_shape.unwrap_or(
            x.extract::<PyReadonlyArrayDyn<'_, f32>>()
                .map(|a| a.shape().to_vec())
                .or_else(|_| {
                    x.extract::<PyReadonlyArrayDyn<'_, Complex32>>()
                        .map(|a| a.shape().to_vec())
                })?,
        );
        let cd = channel_dim;
        let sample = match center_fraction {
            Some(cf) if log_scaling && shape.len() >= cd + 3 => {
                let (sh, sw) = (shape[cd + 1], shape[cd + 2]);
                let (ch, cw) = (
                    ((sh as f64 * cf) as usize).max(1),
                    ((sw as f64 * cf) as usize).max(1),
                );
                stats::crop2(
                    &mag,
                    &shape,
                    (cd + 1, cd + 2),
                    ((sh - ch) / 2, (sw - cw) / 2),
                    (ch, cw),
                )
                .map_err(err)?
            }
            _ => mag,
        };
        return py
            .detach(|| norm::quantile_scale(&sample, percentile, eps, t))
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
    let need_cf = || {
        center_fraction
            .ok_or_else(|| PyValueError::new_err(format!("{domain} needs center_fraction")))
    };
    let keep = match domain {
        "image" => Keep::All,
        "acs" if phase_encode_axis == -2 => {
            Keep::Rows(acs_lines(h, need_cf()?, AcsRule::RoundOnDc { min: 1 }))
        }
        "acs" => Keep::Cols(acs_lines(w, need_cf()?, AcsRule::RoundOnDc { min: 1 })),
        "acs_window" => {
            let (r, k) = acs_window(h, w, need_cf()?);
            Keep::Window(r, k)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown scale domain {domain:?}; one of kspace, image, acs, acs_window"
            )));
        }
    };
    let k = super::c_slice("x", &a)?;
    py.detach(|| image_scale(k, c, n, h, w, &keep, percentile, eps, t))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kspace_scale, m)?)?;
    Ok(())
}
