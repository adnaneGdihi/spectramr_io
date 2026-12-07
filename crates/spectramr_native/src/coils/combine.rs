//! Coil combinations of `kspace_coil_transforms.CoilCombineTransform` and the map normalisation
//! of `coil_basis.unit_coil_rss`, on image-domain coil data `(pre, C, post)`.
//!
//! The FFTs around them are `kernels::fft` (`ifft2c`, `fft2c`). The RSS methods need no kernel of
//! their own: `rss` and `rss_image` are `math::reduce::rss_threads` (`rss_image` with
//! `channel_groups = g` is it over `(g, C / g, post)` on axis 1), and `rss_per_channel` is it over
//! the float32 view `(1, C, 2 post)` of the complex images (RSS of the real and of the imaginary
//! parts, interleaved, i.e. the complex result). What is new here:
//! - [`unit_coil_rss_threads`]: `maps / sqrt(sum_c |s_c|^2 + eps)`; the root is
//!   `reduce::rss_eps_threads` (bitwise torch's sum), the divide is torch's: a complex map times
//!   the reciprocal per component (its complex-by-real kernel), a real map divided.
//! - [`sense_threads`]: `sum_c conj(S_c) x_c / (sum_c |S_c|^2 + eps)`; products without FMA, coil
//!   sums in torch's outer-dim order (groups of 16), the divide as above.
//! - [`sense_floor_threads`]: the same sums over `coil_combine_sense`'s relative floor (a clamp at
//!   a fraction of each slice's peak) instead of `+ eps`.
//!
//! Elementwise over `post`, so the result does not depend on the thread count. Scratch: `pre * post`
//! reals for the root.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::reduce::{COIL_GROUP, Magnitude, rss_eps_threads};
use num_complex::Complex;

/// The owner's division of a map element by its (real) coil root.
pub trait OverRoot: Magnitude {
    fn over(self, d: Self::R) -> Self;
}
impl OverRoot for f32 {
    fn over(self, d: f32) -> f32 {
        self / d
    }
}
impl OverRoot for f64 {
    fn over(self, d: f64) -> f64 {
        self / d
    }
}
impl<T: Real> OverRoot for Complex<T> {
    fn over(self, d: T) -> Self {
        let r = T::from_f64(1.0) / d;
        Complex::new(self.re * r, self.im * r)
    }
}

/// `unit_coil_rss(maps, coil_dim=1, eps)` of `(pre, C, post)` maps into `out`.
pub fn unit_coil_rss_threads<M: OverRoot>(
    maps: &[M],
    shape: (usize, usize, usize),
    eps: M::R,
    out: &mut [M],
    threads: usize,
) -> Result<()> {
    let (pre, c, post) = shape;
    if out.len() != maps.len() {
        return Err(Error::Value("unit_coil_rss: out must match maps".into()));
    }
    let mut root = vec![eps; pre * post];
    rss_eps_threads(maps, &[pre, c, post], 1, eps, &mut root, threads)?;
    if post == 0 || c == 0 {
        return Ok(());
    }
    let t = scoped_par::threads_for(2 * std::mem::size_of_val(maps), threads);
    scoped_par::try_for_each_run(out, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            let r = first + k;
            let d = &root[(r / c) * post..(r / c + 1) * post];
            for ((o, &m), &s) in row.iter_mut().zip(&maps[r * post..(r + 1) * post]).zip(d) {
                *o = m.over(s);
            }
        }
        Ok(())
    })
}

/// `CoilCombineTransform._sense_combine`'s image step: `(pre, C, post)` images and maps into the
/// `(pre, post)` combined image.
pub fn sense_threads<T: Real>(
    img: &[Complex<T>],
    maps: &[Complex<T>],
    shape: (usize, usize, usize),
    eps: T,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let (pre, c, post) = shape;
    if img.len() != pre * c * post || maps.len() != img.len() || out.len() != pre * post {
        return Err(Error::Value(format!(
            "sense: images {}, maps {}, out {} for ({pre}, {c}, {post})",
            img.len(),
            maps.len(),
            out.len()
        )));
    }
    if post == 0 {
        return Ok(());
    }
    let t = scoped_par::threads_for(3 * std::mem::size_of_val(img), threads);
    let sq = |s: Complex<T>| {
        let m = s.magnitude();
        m * m
    };
    scoped_par::try_for_each_run(out, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            let p = first + k;
            for (q, o) in row.iter_mut().enumerate() {
                let (num, den) = coil_sums(img, maps, (p, c, post, q), sq);
                *o = num.over(den + eps);
            }
        }
        Ok(())
    })
}

/// `(sum_c conj(S_c) x_c, sum_c sq(S_c))` at point `q` of slice `p`, coils in torch's groups.
#[inline(always)]
fn coil_sums<T: Real>(
    img: &[Complex<T>],
    maps: &[Complex<T>],
    (p, c, post, q): (usize, usize, usize, usize),
    sq: impl Fn(Complex<T>) -> T,
) -> (Complex<T>, T) {
    let (mut num, mut den) = (Complex::new(T::ZERO, T::ZERO), T::ZERO);
    for g in (0..c).step_by(COIL_GROUP) {
        let (mut gn, mut gd) = (Complex::new(T::ZERO, T::ZERO), T::ZERO);
        for ch in g..(g + COIL_GROUP).min(c) {
            let i = (p * c + ch) * post + q;
            let (s, x) = (maps[i], img[i]);
            gn.re = gn.re + (s.re * x.re + s.im * x.im);
            gn.im = gn.im + (s.re * x.im - s.im * x.re);
            gd = gd + sq(s);
        }
        if g == 0 {
            (num, den) = (gn, gd);
        } else {
            (num.re, num.im, den) = (num.re + gn.re, num.im + gn.im, den + gd);
        }
    }
    (num, den)
}

/// `coil_combine_sense(img, maps, min_support_frac)` (`coil_sensitivity.py:456`): the numerator
/// over `sum_c |S_c|^2` (as `(conj(S) S).real`) clamped below at
/// `max(frac * peak_p, tiny)`, `peak_p` the slice's maximum over `post` (NaN if any is NaN, as
/// `amax`). `(pre, C, post)` in, `(pre, post)` out. Scratch: `pre * post` reals.
pub fn sense_floor_threads<T: Real>(
    img: &[Complex<T>],
    maps: &[Complex<T>],
    shape: (usize, usize, usize),
    min_support_frac: f64,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let (pre, c, post) = shape;
    if img.len() != pre * c * post || maps.len() != img.len() || out.len() != pre * post {
        return Err(Error::Value(format!(
            "sense: images {}, maps {}, out {} for ({pre}, {c}, {post})",
            img.len(),
            maps.len(),
            out.len()
        )));
    }
    if post == 0 {
        return Ok(());
    }
    let t = scoped_par::threads_for(3 * std::mem::size_of_val(img), threads);
    let mut den = vec![T::ZERO; pre * post];
    let sq = |s: Complex<T>| s.re * s.re + s.im * s.im;
    scoped_par::try_for_each_run(&mut den, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            for (q, d) in row.iter_mut().enumerate() {
                *d = coil_sums(img, maps, (first + k, c, post, q), sq).1;
            }
        }
        Ok(())
    })?;
    let tiny = T::from_f64(if std::mem::size_of::<T>() == 4 {
        f64::from(f32::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    });
    let frac = T::from_f64(min_support_frac);
    let floors: Vec<T> = den
        .chunks_exact(post)
        .map(|row| {
            let peak = row.iter().fold(T::NEG_INFINITY, |a, &v| {
                if a.is_nan() || v.is_nan() {
                    v + a
                } else if v > a {
                    v
                } else {
                    a
                }
            });
            let f = frac * peak;
            if f.is_nan() || f >= tiny { f } else { tiny }
        })
        .collect();
    scoped_par::try_for_each_run(out, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            let p = first + k;
            let floor = floors[p];
            for (q, o) in row.iter_mut().enumerate() {
                let num = coil_sums(img, maps, (p, c, post, q), sq).0;
                let d = den[p * post + q];
                // torch's clamp propagates a NaN from either side.
                let d = if d.is_nan() || floor.is_nan() {
                    d + floor
                } else if d >= floor {
                    d
                } else {
                    floor
                };
                *o = num.over(d);
            }
        }
        Ok(())
    })
}
