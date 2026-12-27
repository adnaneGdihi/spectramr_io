//! `coil_sensitivity.estimate_csm_rss`: each coil's low-resolution image over the root sum of
//! squares of all of them. The images come from the centred `acs_size` square of k-space under a
//! Hann window, zero elsewhere, so the maps lie on the grid of the full image and no undersampled
//! line enters. Where the object has no signal the maps are noise.
//!
//! The caller confines the k-space (`calibrated::window`), [`taper`] weighs what it kept, and
//! [`rss_maps_threads`] transforms and divides; every step is an existing kernel
//! (`kernels::fft::fft2c_into`, `math::reduce::rss_threads`, `Elem::over`).
//! Peak memory beyond the maps: one real `(B, H, W)`.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Dir, FftReal, fft2c_into};
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::reduce::rss_threads;
use num_complex::Complex;
use std::ops::Range;

/// `estimate_csm_rss`'s floor on the root.
pub const RSS_EPS: f64 = 1e-8;

/// The Hann weights of an `n`-wide window, 1 at `n / 2` (DC) for odd widths too.
fn hann<T: Real>(n: usize) -> Vec<T> {
    (0..n)
        .map(|i| {
            let turn = (i as f64 - (n / 2) as f64) / n as f64;
            T::from_f64(0.5 + 0.5 * (std::f64::consts::TAU * turn).cos())
        })
        .collect()
}

/// The separable Hann window over `rows x cols` of every `h x w` plane of `kspace`, in place; the
/// bins outside are not touched.
pub fn taper<T: Real>(
    kspace: &mut [Complex<T>],
    [h, w]: [usize; 2],
    (rows, cols): &(Range<usize>, Range<usize>),
) {
    let (wr, wc) = (hann::<T>(rows.len()), hann::<T>(cols.len()));
    for plane in kspace.chunks_exact_mut(h * w) {
        for (line, &a) in plane.chunks_exact_mut(w).skip(rows.start).zip(&wr) {
            for (z, &b) in line[cols.clone()].iter_mut().zip(&wc) {
                let f = a * b;
                *z = Complex::new(z.re * f, z.im * f);
            }
        }
    }
}

/// The coil images of `kspace` `(B, C, H, W)` over their coil RSS plus 1e-8, into `out` (same
/// shape).
pub fn rss_maps_threads<T: FftReal>(
    kspace: &[Complex<T>],
    [b, c, h, w]: [usize; 4],
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()>
where
    Complex<T>: Elem<R = T>,
{
    let (n, hw) = (b * c * h * w, h * w);
    if kspace.len() != n || out.len() != n || n == 0 {
        return Err(Error::Value(format!(
            "rss maps: kspace {} and out {} for [{b}, {c}, {h}, {w}]",
            kspace.len(),
            out.len()
        )));
    }
    fft2c_into(kspace, out, (h, w, 1), Dir::Inverse, threads)?;
    let mut root = vec![T::ZERO; b * hw];
    rss_threads(out, &[b, c, hw], 1, &mut root, threads)?;
    let eps = <T as Real>::from_f64(RSS_EPS);
    let t = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    scoped_par::try_for_each_run(out, hw, t, |first, run| -> Result<()> {
        for (k, plane) in run.chunks_exact_mut(hw).enumerate() {
            let at = (first + k) / c * hw;
            for (z, &r) in plane.iter_mut().zip(&root[at..at + hw]) {
                *z = z.over(r + eps);
            }
        }
        Ok(())
    })
}
