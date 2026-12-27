//! Coil sensitivity maps by power iteration on the local coil covariance (Walsh, Gmitro and
//! Marcellin, Magn Reson Med 2000;43:682-690, with white noise) for `(B, C, H, W)` k-space (DC at
//! the centre), batched over the slices `B`. The device path (`backend::cuda::power_iter`) runs
//! the same steps in the same order.
//!
//! With `x = ifft2c(kspace)` the coil images of one slice:
//! 1. `R(p) = box(x x^H)(p)`: the `C x C` products of each pixel averaged over a `k x k` window
//!    that covers rows and columns `i - k/2 .. i - k/2 + k - 1`, for even and odd `k`. Outside the
//!    image the coil images count as zero, so the window shrinks at the border; the divisor stays
//!    `k^2`, which does not move an eigenvector.
//! 2. The reference `r`: `REF_STEPS` power steps on the covariance of the whole slice, from the
//!    first coil that holds at least half the energy of the strongest ([`Slice::of`]). It is the
//!    slice's dominant virtual coil; equal eigenvalues give a mixture of theirs, not a jump.
//! 3. `v <- R v / ||R v||`, `num_iter` times from `v = r`. Where `r` is all but orthogonal to the
//!    window's signal (`||R r|| <= 1e-3 tr R`) the start is the window's strongest coil instead.
//! 4. The phase of `r^H v` is taken off each pixel, so the maps are as smooth as the sensitivities
//!    wherever these are not orthogonal to `r`.
//!
//! The limit is the eigenvector of `R(p)` with the largest eigenvalue; the remaining error falls by
//! `lambda_2 / lambda_1` per step. The maps have unit norm over the coils. A pixel whose window
//! holds no signal at all (`R v = 0`) is zero in every coil. A slice with a non-finite sample is
//! NaN throughout. The scale of the k-space does not matter: each slice is brought to unit mean
//! energy by a power of two ([`Slice::of`]).
//!
//! `R` takes `C^2` real planes, so it is formed for [`band_rows`] rows of one slice at a time
//! (`power_iter_band`): the box is `kernels::conv::correlate1d` over the band and its window's
//! overlap, the same sums whatever the band. No fused multiply-add, which the device kernels
//! mirror. Peak memory: `x` (the input's size) and per thread `C^2 (rows + k) W` reals.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Dir, FftReal, fft2c_into};
use super::super::kernels::linalg::gram::gram_threads;
use super::super::kernels::linalg::{C64, Planes};
use super::power_iter_band::{Band, band};
use num_complex::Complex;

/// The window's side and the number of power steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerIter {
    pub kernel_size: usize,
    pub num_iter: usize,
}

/// Power steps of the reference on the slice's covariance.
pub const REF_STEPS: usize = 64;
/// `||R r||^2 / tr(R)^2` at or below which a pixel starts from its strongest coil.
pub const BLIND: f64 = 1e-6;

/// Checks `(B, C, H, W)` and the settings: every extent, `kernel_size` and `num_iter` at least 1;
/// returns the element count. The device path takes its checks from here.
pub fn check(shape: [usize; 4], p: &PowerIter) -> Result<usize> {
    let n = check_shape(shape)?;
    if p.kernel_size == 0 || p.num_iter == 0 {
        return Err(Error::Value(format!(
            "kernel_size and num_iter must be at least 1, got {} and {}",
            p.kernel_size, p.num_iter
        )));
    }
    Ok(n)
}

/// The number of elements of a `(B, C, H, W)` k-space; an empty or overflowing shape is refused.
pub fn check_shape(shape: [usize; 4]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(Error::Value(format!(
            "coil maps need a non-empty (B, C, H, W) k-space, got {shape:?}"
        )));
    }
    shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Overflow(format!("k-space {shape:?} overflows")))
}

/// The image rows whose windows reach into `rows`: `rows` widened by the window, within `0..h`.
pub fn reach(rows: &std::ops::Range<usize>, h: usize, k: usize) -> std::ops::Range<usize> {
    rows.start.saturating_sub(k / 2)..h.min(rows.end + (k - k / 2 - 1))
}

/// Rows per band on the host.
fn band_rows(c: usize) -> usize {
    if c <= 32 { 32 } else { 8 }
}

/// What a slice's covariance gives all its pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    /// The unit reference `r`; its coil `j` of the start is real and not negative.
    pub reference: Vec<C64>,
    /// The power of two that brings the mean energy per pixel to `[1, 4)`; 1 without signal.
    pub scale: f64,
}

impl Slice {
    /// From the row-major `C x C` covariance `g`, `sum_p x x^H / (H W)`.
    pub fn of(g: &[C64], c: usize) -> Slice {
        let diag = |i: usize| g[i * c + i].re;
        let trace = (0..c).fold(0.0, |a, i| a + diag(i));
        if !trace.is_finite() {
            let nan = C64::new(f64::NAN, f64::NAN);
            return Slice {
                reference: vec![nan; c],
                scale: f64::NAN,
            };
        }
        let most = (0..c).fold(0.0, |a: f64, i| if diag(i) > a { diag(i) } else { a });
        let first = (0..c).find(|&i| diag(i) >= 0.5 * most).unwrap_or(0);
        let mut r = vec![C64::default(); c];
        r[first] = C64::new(1.0, 0.0);
        if trace <= 0.0 {
            return Slice {
                reference: r,
                scale: 1.0,
            };
        }
        for _ in 0..REF_STEPS {
            let w: Vec<C64> = g
                .chunks_exact(c)
                .map(|row| {
                    row.iter()
                        .zip(&r)
                        .fold(C64::default(), |a, (m, v)| a + m * v)
                })
                .collect();
            let n = w.iter().fold(0.0, |a, z| a + (z.re * z.re + z.im * z.im));
            let inv = 1.0 / n.sqrt();
            r.iter_mut()
                .zip(&w)
                .for_each(|(o, z)| *o = C64::new(z.re * inv, z.im * inv));
        }
        let half = (trace.log2().floor() as i32).div_euclid(2);
        Slice {
            reference: r,
            scale: 2f64.powi(-half.clamp(-126, 126)),
        }
    }
}

/// The maps of `kspace` `(B, C, H, W)` into `out` (same shape) on `threads`. Bitwise independent
/// of the thread count.
pub fn power_iter_threads<T: FftReal>(
    kspace: &[Complex<T>],
    shape: [usize; 4],
    p: &PowerIter,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let n = check(shape, p)?;
    let [b, c, h, w] = shape;
    let (hw, slab) = (h * w, c * h * w);
    if kspace.len() != n || out.len() != n {
        return Err(Error::Value(format!(
            "kspace and maps must hold {n} elements for {shape:?}, got {} and {}",
            kspace.len(),
            out.len()
        )));
    }
    let t = scoped_par::threads_for(n * std::mem::size_of::<Complex<T>>(), threads);
    let mut x = vec![Complex::new(T::ZERO, T::ZERO); n];
    fft2c_into(kspace, &mut x, (h, w, 1), Dir::Inverse, t)?;
    let mut g = vec![C64::default(); b * c * c];
    let planes = Planes::Complex(&x);
    gram_threads(planes, (b, c, hw), 0..hw, None, false, &mut g, t)?;
    let slices: Vec<Slice> = g.chunks_exact(c * c).map(|m| Slice::of(m, c)).collect();
    let rows = band_rows(c);
    let mut bands = Vec::with_capacity(b * h.div_ceil(rows));
    for (bi, maps) in out.chunks_exact_mut(slab).enumerate() {
        let mut coils: Vec<_> = maps
            .chunks_exact_mut(hw)
            .map(|m| m.chunks_mut(rows * w))
            .collect();
        for lo in (0..h).step_by(rows) {
            bands.push(Band {
                x: &x[bi * slab..][..slab],
                slice: &slices[bi],
                rows: lo..h.min(lo + rows),
                maps: coils.iter_mut().filter_map(Iterator::next).collect(),
            });
        }
    }
    scoped_par::try_for_each_owned(bands, t, |b| band(b, [c, h, w], p))
}
