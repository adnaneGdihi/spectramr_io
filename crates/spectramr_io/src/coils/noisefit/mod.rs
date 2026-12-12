//! The self-calibrated coil noise covariance of one scan, from its own coil null space:
//! `scan_coil_calibration.fit_scan_covariance` over `coil_sensitivity.estimate_csm_espirit(
//! return_subspace=True)` and `coil_noise_fit.estimate_covariance_from_nullspace`.
//!
//! A physical image is rank one in coil space, so `P_q y_q` (`P_q` the ESPIRiT null projector of
//! pixel `q`) is noise however bright the anatomy is, and every pixel observes `Sigma_n`. The fit
//! minimises `sum_q || P_q (y_q y_q^H - Sigma) P_q ||_F^2` over the slices: a `C^2 x C^2` solve
//! (`solve`), divided by the fraction of phase-encode columns it was fitted on (`support`).
//!
//! Where this differs from the owner, all below its tolerance and measured in `tests/test_noise_fit.py`:
//! the null projectors are never materialised (each pixel's `P` is formed and summed in float64,
//! `accum`); `M_q` is the 2-D DFT of the calibration correlation (as `espirit.rs`) instead of the
//! FFT of the kept singular vectors; the eigensolvers are this crate's, not LAPACK's; the
//! calibration window is rounded to float32 for complex128 input. The ACS leak bound the owner
//! logs under `acs` is a diagnostic and is not computed.

pub mod accum;
pub mod solve;
pub mod support;

#[cfg(test)]
mod tests;

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{self, Dir, FftReal};
use super::super::kernels::linalg::C64;
use super::super::kernels::math::Real;
use super::espirit::Espirit;
use super::espirit::subspace::calibration_correlation;
use super::espirit_dft::{QB, RowDft};
use accum::{Pixels, Rows, add_identity, partial_len};
use num_complex::Complex;
pub use support::{FitSupport, Policy, fit_support};

/// `estimate_covariance_from_nullspace`'s `max_condition`.
pub const MAX_CONDITION: f64 = 1e6;
/// Bytes of partials one fit may hold before rows are merged into fewer blocks.
const PARTIAL_BUDGET: usize = 32 << 20;

/// The ESPIRiT settings of the fit: `DEFAULT_CALIBRATION` plus `estimate_csm_espirit`'s
/// `sigma_threshold` default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    pub acs_size: usize,
    pub kernel_size: usize,
    pub eigen_threshold: f64,
    pub sigma_threshold: f64,
}

impl Default for Calibration {
    fn default() -> Self {
        Calibration {
            acs_size: 24,
            kernel_size: 6,
            eigen_threshold: 0.95,
            sigma_threshold: 0.02,
        }
    }
}

/// A fitted `Sigma_n` and what it was fitted on.
#[derive(Clone, Debug)]
pub struct Fit {
    /// Row-major `(C, C)`, already divided by `fit_fraction`.
    pub covariance: Vec<C64>,
    pub c: usize,
    pub fit_fraction: f64,
    pub sampled_fraction: f64,
    pub restricted: bool,
    pub condition: f64,
}

/// The centred `(rows, cols)` ACS window of `espirit_acs_window`.
pub fn acs_window(h: usize, w: usize, acs: usize) -> ((usize, usize), (usize, usize)) {
    let (ah, aw) = (acs.min(h), acs.min(w));
    let (h0, w0) = (h / 2 - ah / 2, w / 2 - aw / 2);
    ((h0, h0 + ah), (w0, w0 + aw))
}

pub(crate) fn espirit_of(cal: &Calibration) -> Espirit {
    Espirit {
        kernel_size: cal.kernel_size,
        sigma_threshold: cal.sigma_threshold,
        eigen_threshold: cal.eigen_threshold,
        phase_ref_coil: 0,
        max_n_keep: None,
    }
}

/// Refusals both backends share: the geometry, the policy and the calibration window.
pub fn check(
    (s, c, h, w): (usize, usize, usize, usize),
    support: &[bool],
    cal: &Calibration,
) -> Result<()> {
    if s == 0 || c == 0 || h == 0 || w == 0 {
        return Err(Error::Value(format!(
            "k-space must be non-empty (S, C, H, W), got {:?}",
            (s, c, h, w)
        )));
    }
    if support.len() != w {
        return Err(Error::Value(format!(
            "support covers {} phase-encode columns, k-space has {w}.",
            support.len()
        )));
    }
    let ((r0, r1), (c0, c1)) = acs_window(h, w, cal.acs_size);
    let k = cal.kernel_size;
    if k == 0 || r1 - r0 < k || c1 - c0 < k {
        return Err(Error::Value(format!(
            "ESPIRiT ACS region ({}x{}) must be >= kernel_size ({k}) in both dimensions; \
             increase acs_size or reduce kernel_size.",
            r1 - r0,
            c1 - c0
        )));
    }
    if cal.eigen_threshold.is_nan() || cal.eigen_threshold >= 1.0 || cal.sigma_threshold.is_nan() {
        return Err(Error::Value("eigen_threshold must be < 1".into()));
    }
    if s * h * w < c * c {
        return Err(Error::Runtime(format!(
            "UnidentifiableCovarianceError: {} pixel(s) cannot determine a {c}x{c} covariance \
             ({} unknowns).",
            s * h * w,
            c * c
        )));
    }
    Ok(())
}

/// The calibration correlation `R` of every slice of `k` `(S, C, H, W)`: the window of the
/// k-space as given, rounded to float32 as the ESPIRiT binding takes it.
pub fn correlations<T: FftReal>(
    k: &[Complex<T>],
    (s, c, h, w): (usize, usize, usize, usize),
    cal: &Calibration,
    threads: usize,
) -> Result<Vec<Vec<C64>>> {
    let ((r0, r1), (c0, c1)) = acs_window(h, w, cal.acs_size);
    let (ah, aw) = (r1 - r0, c1 - c0);
    let e = espirit_of(cal);
    (0..s)
        .map(|si| {
            let mut acs = Vec::with_capacity(c * ah * aw);
            for ch in 0..c {
                for y in r0..r1 {
                    let row = &k[((si * c + ch) * h + y) * w..][c0..c1];
                    acs.extend(
                        row.iter()
                            .map(|z| Complex::new(z.re.to_f64() as f32, z.im.to_f64() as f32)),
                    );
                }
            }
            calibration_correlation(&acs, (c, ah, aw), &e, threads).map(|r| r.0)
        })
        .collect()
}

/// Row blocks per slice: fixed by `C` and the slice count, so partials never follow the threads.
pub fn blocks_per_slice(c: usize, s: usize, h: usize) -> usize {
    (PARTIAL_BUDGET / (partial_len(c) * 16 * s)).clamp(1, h)
}

/// `fit_scan_covariance(kspace, support, support_policy=policy)` for `kspace` `(S, C, H, W)` on
/// the host, `threads` workers; the result in `T`'s precision is the caller's to round.
pub fn fit_host<T: FftReal>(
    k: &[Complex<T>],
    shape: (usize, usize, usize, usize),
    support: &[bool],
    policy: Policy,
    cal: &Calibration,
    max_condition: f64,
    threads: usize,
) -> Result<Fit> {
    let (s, c, h, w) = shape;
    check(shape, support, cal)?;
    if k.len() != s * c * h * w {
        return Err(Error::Value(format!(
            "k-space has {} values, shape {shape:?} needs {}",
            k.len(),
            s * c * h * w
        )));
    }
    let fs = fit_support(support, policy, cal.acs_size)?;
    let rs = correlations(k, shape, cal, threads)?;
    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut img = vec![zero; k.len()];
    if fs.restricted {
        for (i, (d, src)) in img.iter_mut().zip(k).enumerate() {
            *d = if fs.columns[i % w] { *src } else { zero };
        }
        fft::fft2c(&mut img, (h, w, 1), Dir::Inverse, threads)?;
    } else {
        fft::fft2c_into(k, &mut img, (h, w, 1), Dir::Inverse, threads)?;
    }
    let (plen, bps) = (partial_len(c), blocks_per_slice(c, s, h));
    let mut parts = vec![C64::default(); plen * s * bps];
    let mkl = super::super::kernels::backend::use_mkl()?;
    let rows: Vec<Rows> = rs
        .iter()
        .map(|r| Rows::new(r, cal.kernel_size, (c, h, w)))
        .collect();
    scoped_par::try_for_each_run(&mut parts, plen, threads, |first, run| -> Result<()> {
        let mut px = Pixels::new(c, cal.eigen_threshold);
        let dft = RowDft::new(mkl)?;
        let mut t = vec![C64::default(); rows[0].t_len()];
        let mut y = vec![C64::default(); c];
        for (n, acc) in run.chunks_exact_mut(plen).enumerate() {
            let (si, b) = ((first + n) / bps, (first + n) % bps);
            for row in b * h / bps..(b + 1) * h / bps {
                rows[si].row(row, &mut t);
                for q0 in (0..w).step_by(QB) {
                    let m = QB.min(w - q0);
                    let mut mb = std::mem::take(&mut px.mb);
                    rows[si].block(&dft, &t, q0, &mut mb[..m * c * c])?;
                    for (i, mq) in mb.chunks_exact(c * c).take(m).enumerate() {
                        for (ch, yv) in y.iter_mut().enumerate() {
                            let z = img[((si * c + ch) * h + row) * w + q0 + i];
                            *yv = C64::new(z.re.to_f64(), z.im.to_f64());
                        }
                        px.add(mq, &y, acc)?;
                    }
                    px.mb = mb;
                }
            }
        }
        Ok(())
    })?;
    let mut total = vec![C64::default(); plen];
    for p in parts.chunks_exact(plen) {
        for (a, b) in total.iter_mut().zip(p) {
            *a += b;
        }
    }
    add_identity(&mut total, c);
    finish(&total, c, &fs, support, max_condition)
}

/// The host end both backends share: solve the totals, divide by the fit fraction.
pub fn finish(
    total: &[C64],
    c: usize,
    fs: &FitSupport,
    support: &[bool],
    max_condition: f64,
) -> Result<Fit> {
    let (normal, rhs) = total.split_at(c.pow(4));
    let solved = solve::solve(normal, &rhs[..c * c], c, max_condition)?;
    let sampled = support.iter().filter(|&&s| s).count() as f64 / support.len() as f64;
    Ok(Fit {
        covariance: solved.sigma.iter().map(|z| z / fs.fraction).collect(),
        c,
        fit_fraction: fs.fraction,
        sampled_fraction: sampled,
        restricted: fs.restricted,
        condition: solved.condition,
    })
}
