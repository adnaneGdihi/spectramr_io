//! Python bindings of the host stream draws of the k-t and SLE-budget masks: the CPU entries of
//! what `device_rest.rs` runs on CUDA, bitwise the same `(seed, index)` draws. Masks are
//! C-contiguous (`float32` k-t, `uint8` SLE) written into the caller's array with the GIL released.

use super::super::plane::{err, threads_of};
use super::super::{c_slice, c_slice_mut};
use crate::core::error::Error;
use crate::core::scoped_par;
use crate::masks::kt::KtMask;
use crate::masks::sle;
use crate::rng::Stream;
use crate::rng::stream::end_of;
use numpy::{
    PyReadonlyArray1, PyReadonlyArray3, PyReadwriteArray1, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

/// `out` `(frames, h, w)` float32 k-t Gaussian variable-density masks (`1.0` sampled) from the
/// uniforms `start + f h w + i` of the stream `seed`; `line` is a 1-D `(ky,)` grid (`w == 1`).
/// Refused as the owner's `kt_variable_density_mask` is.
#[pyfunction]
#[pyo3(signature = (h, w, line, acceleration, center_fraction, sigma, seed, start, out, threads=None))]
#[allow(clippy::too_many_arguments)]
fn kt_mask_into(
    py: Python<'_>,
    h: usize,
    w: usize,
    line: bool,
    acceleration: f64,
    center_fraction: f64,
    sigma: f64,
    seed: u64,
    start: u64,
    mut out: PyReadwriteArray3<'_, f32>,
    threads: Option<usize>,
) -> PyResult<()> {
    if out.shape()[1..] != [h, w] {
        return Err(PyValueError::new_err(format!(
            "out holds {:?} frames of planes, the grid is ({h}, {w})",
            out.shape()
        )));
    }
    let threads = threads_of(threads)?;
    let m = KtMask {
        grid: [h, w],
        acceleration,
        center_fraction,
        sigma,
    };
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        let stream = Stream::from_owner_seed(seed);
        end_of(start, dst.len())?;
        m.fill(line, threads, dst, |f, u| {
            stream.fill_uniform_f32(start + (f * h * w) as u64, u)
        })
    })
    .map_err(err)
}

/// `out` `(B, h, w)` uint8: mask `b` is `sle_budget` of `n_points[b]` bins of `allowed[b]` (all
/// bins when absent) from the stream `seeds[b]`. `shots` and `status` (int32 `B`): the shots used,
/// and 0, 1 `n_points` over the allowed bins, 2 the 4096-shot cap reached first; a mask with a
/// status is left zero, where the device leaves the bins found so far.
#[pyfunction]
#[pyo3(signature = (h, w, n_points, seeds, out, shots, status, allowed=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn sle_budget_masks_into(
    py: Python<'_>,
    h: usize,
    w: usize,
    n_points: PyReadonlyArray1<'_, i64>,
    seeds: PyReadonlyArray1<'_, u64>,
    mut out: PyReadwriteArray3<'_, u8>,
    mut shots: PyReadwriteArray1<'_, i32>,
    mut status: PyReadwriteArray1<'_, i32>,
    allowed: Option<PyReadonlyArray3<'_, u8>>,
    threads: Option<usize>,
) -> PyResult<()> {
    let b = out.shape()[0];
    let bad = h == 0
        || w == 0
        || out.shape()[1..] != [h, w]
        || n_points.len() != b
        || seeds.len() != b
        || shots.len() != b
        || status.len() != b
        || allowed.as_ref().is_some_and(|a| a.shape() != [b, h, w]);
    if bad {
        return Err(PyValueError::new_err(format!(
            "{b} masks of ({h}, {w}) need as many n_points, seeds, shots and status, and an allowed of the same shape"
        )));
    }
    let (n, s) = (c_slice("n_points", &n_points)?, c_slice("seeds", &seeds)?);
    if let Some(&bad) = n.iter().find(|&&v| v < 0) {
        return Err(PyValueError::new_err(format!("negative n_points {bad}")));
    }
    let al = allowed
        .as_ref()
        .map(|a| c_slice("allowed", a))
        .transpose()?;
    let threads = threads_of(threads)?;
    let dst = c_slice_mut("out", &mut out)?;
    let (used, code): (Vec<AtomicI32>, Vec<AtomicI32>) = (0..b)
        .map(|_| (AtomicI32::new(0), AtomicI32::new(0)))
        .unzip();
    py.detach(|| {
        scoped_par::try_for_each_run(dst, h * w, threads, |first, run| -> Result<(), Error> {
            for (k, m) in run.chunks_exact_mut(h * w).enumerate() {
                let i = first + k;
                let allowed_i = al.map(|a| &a[i * h * w..(i + 1) * h * w]);
                let stream = Stream::from_owner_seed(s[i]);
                match sle::sle_budget(h, w, n[i] as usize, allowed_i, &stream) {
                    Ok((mask, n_shots)) => {
                        m.copy_from_slice(&mask);
                        used[i].store(n_shots as i32, Relaxed);
                    }
                    Err(Error::Value(_)) => code[i].store(1, Relaxed),
                    Err(Error::Runtime(_)) => code[i].store(2, Relaxed),
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        })
    })
    .map_err(err)?;
    let (sh, st) = (
        c_slice_mut("shots", &mut shots)?,
        c_slice_mut("status", &mut status)?,
    );
    for i in 0..b {
        sh[i] = used[i].load(Relaxed);
        st[i] = code[i].load(Relaxed);
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kt_mask_into, m)?)?;
    m.add_function(wrap_pyfunction!(sle_budget_masks_into, m)?)?;
    Ok(())
}
