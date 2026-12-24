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
//! - [`sense_floor_threads`]: the one SENSE combine, `coil_combine_sense`'s
//!   `sum_c conj(S_c) x_c / max(sum_c |S_c|^2, floor)`, the floor a fraction of each plane's
//!   peak; products without FMA, coil sums in torch's outer-dim order (groups of 16), the divide
//!   as above. The stage's `+ 1e-8` form reached hundreds of times the image outside the map
//!   support and is gone.
//!
//! Elementwise over `post`, so the result does not depend on the thread count. Scratch: `pre * post`
//! reals for the root.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::canon::canon_c;
use super::super::kernels::math::coil_sum::COIL_GROUP;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::reduce::rss_eps_threads;
use num_complex::Complex;

/// `unit_coil_rss(maps, coil_dim=1, eps)` of `(pre, C, post)` maps into `out`.
pub fn unit_coil_rss_threads<M: Elem>(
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

/// The unnormalised SENSE adjoint `sum_c conj(S_c) x_c`, [`sense_floor_threads`]' numerator:
/// `(pre, C, post)` images and maps in, `(pre, post)` out.
pub fn sense_adjoint_threads<T: Real>(
    img: &[Complex<T>],
    maps: &[Complex<T>],
    (pre, c, post): (usize, usize, usize),
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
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
    let t = scoped_par::threads_for(2 * std::mem::size_of_val(img), threads);
    scoped_par::try_for_each_run(out, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            for (q, o) in row.iter_mut().enumerate() {
                *o = canon_c(coil_sums(img, maps, (first + k, c, post, q), |_| T::ZERO).0);
            }
        }
        Ok(())
    })
}

/// `coil_combine_sense`'s floor: `min_support_frac`, a fraction of each plane's peak.
pub const SENSE_MIN_SUPPORT_FRAC: f64 = 1e-2;

/// `coil_combine_sense(img, maps, min_support_frac)` (`coil_sensitivity.py:456`): the numerator
/// over `sum_c |S_c|^2` (as `(conj(S) S).real`) clamped below at `max(frac * peak, tiny)`, `peak`
/// the plane's maximum (NaN if any is NaN, as `amax`). `(pre, C, post)` in, `(pre, post)` out;
/// `plane = (outer, hw, inner)` splits `post`, and each `(pre, outer, inner)` is one plane of
/// `hw` points (a `(D, H, W)` image is `(D, H W, 1)`, an `(H, W, D)` one `(1, H W, D)`).
/// Scratch: `pre * post` reals.
pub fn sense_floor_threads<T: Real>(
    img: &[Complex<T>],
    maps: &[Complex<T>],
    shape: (usize, usize, usize),
    plane: (usize, usize, usize),
    min_support_frac: f64,
    out: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let (pre, c, post) = shape;
    let (outer, hw, inner) = plane;
    if outer.checked_mul(hw).and_then(|v| v.checked_mul(inner)) != Some(post) {
        return Err(Error::Value(format!(
            "sense: planes ({outer}, {hw}, {inner}) do not split {post} points"
        )));
    }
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
    let floor_of = |row: &[T], o: usize, i: usize| {
        let peak = (0..hw)
            .map(|h| row[(o * hw + h) * inner + i])
            .fold(T::NEG_INFINITY, |a, v| {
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
    };
    let floors: Vec<T> = den
        .chunks_exact(post)
        .flat_map(|row| (0..outer * inner).map(move |g| floor_of(row, g / inner, g % inner)))
        .collect();
    scoped_par::try_for_each_run(out, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            let p = first + k;
            for (q, o) in row.iter_mut().enumerate() {
                let floor = floors[p * outer * inner + (q / (hw * inner)) * inner + q % inner];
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
