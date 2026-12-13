//! `coil_sensitivity.estimate_smaps_calibrated(kspace, log_scaled=..., method="power_iter",
//! kernel_size=k, acs_size=a, eps=e)`: confine the calibration to the ACS, estimate, normalise to
//! unit coil RSS. The device path (`backend::cuda::power_iter`) folds the same steps into its load
//! and final kernels.
//!
//! The owner's steps and what runs them here (nothing is re-implemented):
//! 1. `decompress_kspace_log` when `log_scaled`: `kernels::norm::map::log_rescale` (interleaved
//!    complex: `k expm1(min(|k|, 30)) / max(|k|, 1e-8)`), the library's one log rescale.
//! 2. `confine_to_acs(kspace, acs_size)`: every bin outside the centred `a_h x a_w` block zeroed,
//!    the block `kernels::math::axis::centred` (`[n//2 - a//2, + a)`, `a = min(acs, n)`), the window
//!    of `espirit_acs_window` and `extract_acs_region` too. Decompressing first and confining after
//!    is the same per bin as decompressing the kept block only, which is what runs.
//! 3. `estimate_csm_power_iter(kspace, C, kernel_size)` with the owner's `num_iter = 10`, `seed = 0`:
//!    `coils::power_iter`.
//! 4. `maps / sqrt(sum_c |s_c|^2 + eps)`: `coils::combine::unit_coil_rss_threads` (bitwise torch).
//!
//! The owner's `out_size` resize never fires for `power_iter` (its maps are the input's size), so it
//! is not offered. Peak memory: the confined k-space and the unnormalised maps (the input's size
//! each) plus `power_iter`'s.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::axis::centred;
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::norm::map::log_rescale;
use super::super::transforms::project::normalize::{pairs_of, pairs_of_mut};
use super::combine::unit_coil_rss_threads;
use super::power_iter::{PowerIter, power_iter_threads};
use num_complex::Complex;
use std::ops::Range;

/// The owner's iteration count and floors on this path.
pub const NUM_ITER: usize = 10;
/// `decompress_kspace_log`'s floor and `DECOMPRESS_MAGNITUDE_CEILING`.
pub const LOG_EPS: f64 = 1e-8;
pub const LOG_CEILING: f64 = 30.0;

/// The owner's keywords: `acs_size` as `(rows, cols)`, `log_scaled`, `kernel_size` and `eps`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibrated {
    pub acs: (usize, usize),
    pub log_scaled: bool,
    pub kernel_size: usize,
    pub eps: f64,
}

impl Calibrated {
    /// The power iteration it runs.
    pub fn power_iter(&self) -> PowerIter {
        PowerIter {
            kernel_size: self.kernel_size,
            num_iter: NUM_ITER,
        }
    }

    /// The kept `(rows, cols)` of an `h x w` grid; refuses an empty block or a bad floor.
    pub fn window(&self, h: usize, w: usize) -> Result<(Range<usize>, Range<usize>)> {
        if self.acs.0 == 0 || self.acs.1 == 0 {
            return Err(Error::Value(format!(
                "acs_size must be positive, got {:?}",
                self.acs
            )));
        }
        if self.eps.is_nan() || self.eps < 0.0 {
            return Err(Error::Value(format!("eps must be >= 0, got {}", self.eps)));
        }
        Ok((centred(h, self.acs.0), centred(w, self.acs.1)))
    }
}

/// The calibrated maps of `kspace` `(B, C, H, W)` into `out` from the start `v0` `(B, H, W, C)`
/// (`power_iter::start` of seed 0), on `threads`. Bitwise independent of the thread count.
pub fn calibrated_threads<T: FftReal>(
    kspace: &[Complex<T>],
    shape: [usize; 4],
    v0: &[Complex<T>],
    cal: &Calibrated,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()>
where
    Complex<T>: Elem<R = T>,
{
    let p = cal.power_iter();
    let n = super::power_iter::check(shape, &p)?;
    let [b, c, h, w] = shape;
    let (rows, cols) = cal.window(h, w)?;
    if kspace.len() != n || out.len() != n {
        return Err(Error::Value(format!(
            "kspace and maps must hold {n} elements for {shape:?}"
        )));
    }
    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut confined = vec![zero; n];
    for plane in 0..b * c {
        for r in rows.clone() {
            let at = (plane * h + r) * w;
            let (src, dst) = (
                &kspace[at + cols.start..at + cols.end],
                &mut confined[at + cols.start..at + cols.end],
            );
            if cal.log_scaled {
                let (s, d) = (pairs_of(src), pairs_of_mut(dst));
                log_rescale(s, d, 0, 0, LOG_EPS, Some(LOG_CEILING), 1)?;
            } else {
                dst.copy_from_slice(src);
            }
        }
    }
    let mut maps = vec![zero; n];
    power_iter_threads(&confined, shape, v0, &p, &mut maps, threads)?;
    drop(confined);
    unit_coil_rss_threads(&maps, (b, c, h * w), <T as Real>::from_f64(cal.eps), out, threads)
}
