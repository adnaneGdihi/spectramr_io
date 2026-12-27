//! `coil_sensitivity.estimate_smaps_calibrated(kspace, log_scaled=..., method=m, ...)` for the
//! methods this crate computes ([`METHODS`]): decompress, confine (all but ESPIRiT),
//! estimate, normalise to unit coil RSS. `spectramr_io.csm_calibrated` adds the owner's `none` and
//! `file` and refuses `pinn` (a fitted network, which stays in torch). The device path for the
//! power iteration and rss is `backend::cuda::power_iter`.
//!
//! The owner's steps and what runs them here (nothing is re-implemented):
//! 1. `decompress_kspace_log` when `log_scaled`: `kernels::norm::map::log_rescale` (interleaved
//!    complex: `k expm1(min(|k|, 30)) / max(|k|, 1e-8)`), the library's one log rescale.
//! 2. `confine_to_acs(kspace, acs_size)` for `power_iter` and `rss`: every bin outside the centred block
//!    zeroed, the block `kernels::math::axis::centred` (`[n//2 - a//2, + a)`, `a = min(acs, n)`), the
//!    window of `espirit_acs_window` too. Decompressing first and confining after is the same per bin
//!    as decompressing the kept block only, which is what runs.
//! 3. `estimate_smaps(method=...)`: `power_iter::power_iter_threads` (`num_iter = 10`),
//!    `espirit::espirit_threads` on the `centred` window (complex64, as ported), or
//!    `csm_rss::taper` over the kept block and `csm_rss::rss_maps_threads`.
//! 4. `maps / sqrt(sum_c |s_c|^2 + eps)`: `combine::unit_coil_rss_threads` (bitwise torch), after the
//!    owner's resize when the maps are not `out_size` ([`finish_threads`], `file` maps only: every
//!    computed method returns the input's size, so a different `out_size` is refused).
//!
//! Peak memory: a linear copy of the k-space and the unnormalised maps (the input's size each)
//! plus the estimator's.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::interp::bilinear::{Lerp, bilinear};
use super::super::kernels::math::Real;
use super::super::kernels::math::axis::centred;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::norm::map::log_rescale;
use super::super::transforms::project::normalize::{pairs_of, pairs_of_mut};
use super::combine::unit_coil_rss_threads;
use super::csm_rss::{rss_maps_threads, taper};
use super::espirit::{Espirit, espirit_threads};
use super::power_iter::{PowerIter, power_iter_threads};
use num_complex::Complex;
use std::ops::Range;

/// The owner's iteration count and floors on this path.
pub const NUM_ITER: usize = 10;
/// `decompress_kspace_log`'s floor and `DECOMPRESS_MAGNITUDE_CEILING`.
pub const LOG_EPS: f64 = 1e-8;
pub const LOG_CEILING: f64 = 30.0;

/// The estimators this crate runs, by `estimate_smaps`'s name for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    PowerIter,
    Espirit,
    Rss,
}

/// The one name table of the computed methods.
pub const METHODS: &[(&str, Method)] = &[
    ("power_iter", Method::PowerIter),
    ("espirit", Method::Espirit),
    ("rss", Method::Rss),
];

impl Method {
    /// The method named `name`; any other name raises, listing the table.
    pub fn named(name: &str) -> Result<Method> {
        METHODS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, m)| m)
            .ok_or_else(|| {
                let names: Vec<&str> = METHODS.iter().map(|(n, _)| *n).collect();
                Error::Value(format!(
                    "unknown calibrated method {name:?}; computed here: {names:?}"
                ))
            })
    }
}

/// `estimate_csm_espirit`'s keywords `estimate_smaps` does not pass.
pub const ESPIRIT_SIGMA: f64 = 0.02;

/// The owner's keywords: the method, `acs_size` as `(rows, cols)`, `log_scaled`, `kernel_size`,
/// `eigen_threshold` (ESPIRiT) and `eps`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibrated {
    pub method: Method,
    pub acs: (usize, usize),
    pub log_scaled: bool,
    pub kernel_size: usize,
    pub eigen_threshold: f64,
    pub eps: f64,
}

/// The real types of the calibrated maps; ESPIRiT is ported for complex64 only.
pub trait CalReal: FftReal + Lerp {
    #[allow(clippy::too_many_arguments)]
    fn espirit(
        k: &[Complex<Self>],
        chw: (usize, usize, usize),
        win: (Range<usize>, Range<usize>),
        e: &Espirit,
        out: &mut [Complex<Self>],
        threads: usize,
    ) -> Result<usize>;
}

impl CalReal for f32 {
    fn espirit(
        k: &[Complex<f32>],
        chw: (usize, usize, usize),
        (rows, cols): (Range<usize>, Range<usize>),
        e: &Espirit,
        out: &mut [Complex<f32>],
        threads: usize,
    ) -> Result<usize> {
        espirit_threads(k, chw, rows, cols, e, out, threads)
    }
}

impl CalReal for f64 {
    fn espirit(
        _: &[Complex<f64>],
        _: (usize, usize, usize),
        _: (Range<usize>, Range<usize>),
        _: &Espirit,
        _: &mut [Complex<f64>],
        _: usize,
    ) -> Result<usize> {
        Err(Error::Unsupported(
            "calibrated ESPIRiT maps take complex64 k-space (coils::espirit is ported for \
             complex64); pass complex64"
                .into(),
        ))
    }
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

    /// The ESPIRiT settings `estimate_smaps` passes.
    pub fn espirit(&self) -> Espirit {
        Espirit {
            kernel_size: self.kernel_size,
            sigma_threshold: ESPIRIT_SIGMA,
            eigen_threshold: self.eigen_threshold,
            phase_ref_coil: 0,
            max_n_keep: None,
        }
    }
}

/// The calibrated maps of `kspace` `(B, C, H, W)` into `out`. Bitwise independent of the thread
/// count.
pub fn calibrated_threads<T: CalReal>(
    kspace: &[Complex<T>],
    shape: [usize; 4],
    cal: &Calibrated,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()>
where
    Complex<T>: Elem<R = T>,
{
    let n = super::power_iter::check(shape, &cal.power_iter())?;
    let [_, c, h, w] = shape;
    let win = cal.window(h, w)?;
    if kspace.len() != n || out.len() != n {
        return Err(Error::Value(format!(
            "kspace and maps must hold {n} elements for {shape:?}"
        )));
    }
    // ESPIRiT windows for itself; the others need the linear values of the kept block only
    let keep = match cal.method {
        Method::PowerIter | Method::Rss => win.clone(),
        Method::Espirit => (0..h, 0..w),
    };
    let mut lin = linear(kspace, shape, keep, cal.log_scaled)?;
    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut maps = vec![zero; n];
    match cal.method {
        Method::PowerIter => {
            power_iter_threads(&lin, shape, &cal.power_iter(), &mut maps, threads)?
        }
        Method::Rss => {
            taper(&mut lin, [h, w], &win);
            rss_maps_threads(&lin, shape, &mut maps, threads)?
        }
        Method::Espirit => {
            let e = cal.espirit();
            for (k, m) in lin
                .chunks_exact(c * h * w)
                .zip(maps.chunks_exact_mut(c * h * w))
            {
                T::espirit(k, (c, h, w), win.clone(), &e, m, threads)?;
            }
        }
    }
    drop(lin);
    finish_threads(&maps, shape, [h, w], cal.eps, out, threads)
}

/// The kept block of `kspace` (decompressed when `log_scaled`), zero elsewhere.
fn linear<T: FftReal>(
    kspace: &[Complex<T>],
    [b, c, h, w]: [usize; 4],
    (rows, cols): (Range<usize>, Range<usize>),
    log_scaled: bool,
) -> Result<Vec<Complex<T>>> {
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); kspace.len()];
    for plane in 0..b * c {
        for r in rows.clone() {
            let at = (plane * h + r) * w;
            let span = at + cols.start..at + cols.end;
            let (src, dst) = (&kspace[span.clone()], &mut out[span]);
            if log_scaled {
                log_rescale(
                    pairs_of(src),
                    pairs_of_mut(dst),
                    0,
                    0,
                    LOG_EPS,
                    Some(LOG_CEILING),
                    1,
                )?;
            } else {
                dst.copy_from_slice(src);
            }
        }
    }
    Ok(out)
}

/// `interpolate(maps.real) + i interpolate(maps.imag)` of `(planes, h, w)` complex maps onto
/// `(planes, ho, wo)`, bilinear, `align_corners=False`.
fn bilinear_complex<T: Lerp>(
    maps: &[Complex<T>],
    dims: [usize; 3],
    [ho, wo]: [usize; 2],
    threads: usize,
) -> Result<Vec<Complex<T>>> {
    let n = dims[0] * ho * wo;
    let (re, im): (Vec<T>, Vec<T>) = maps.iter().map(|z| (z.re, z.im)).unzip();
    let (mut ro, mut io) = (vec![T::ZERO; n], vec![T::ZERO; n]);
    bilinear(&re, dims, [ho, wo], &mut ro, false, threads)?;
    bilinear(&im, dims, [ho, wo], &mut io, false, threads)?;
    Ok(ro
        .into_iter()
        .zip(io)
        .map(|(r, i)| Complex::new(r, i))
        .collect())
}

/// The owner's last two steps on `(B, C, H, W)` maps: bilinear onto `out_hw` when it differs from
/// `(H, W)` (real and imaginary parts separately, `align_corners=False`), then
/// `maps / sqrt(sum_c |s_c|^2 + eps)` into `out` `(B, C, Ho, Wo)`.
pub fn finish_threads<T: Lerp>(
    maps: &[Complex<T>],
    [b, c, h, w]: [usize; 4],
    [ho, wo]: [usize; 2],
    eps: f64,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()>
where
    Complex<T>: Elem<R = T>,
{
    if eps.is_nan() || eps < 0.0 {
        return Err(Error::Value(format!("eps must be >= 0, got {eps}")));
    }
    let e = <T as Real>::from_f64(eps);
    if (ho, wo) == (h, w) {
        return unit_coil_rss_threads(maps, (b, c, h * w), e, out, threads);
    }
    let resized = bilinear_complex(maps, [b * c, h, w], [ho, wo], threads)?;
    unit_coil_rss_threads(&resized, (b, c, ho * wo), e, out, threads)
}
