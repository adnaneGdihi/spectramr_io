//! The one elementwise normalization pass: a short [`Step`] sequence applied to every element,
//! each step rounding in the dtype with its scalar cast to the dtype (torch's and numpy's weak
//! Python scalars), and the log magnitude rescale of complex pairs.

use super::super::super::core::error::Result;
use super::super::super::core::scoped_par;
use super::super::math::Real;
use super::super::math::elementwise::{CHUNK, Unary, clamp, map_chunks, unary_threads};

/// One rounding step of a normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    Sub(f64),
    Div(f64),
    Mul(f64),
    Add(f64),
    /// torch's `clamp`: NaN stays NaN; either bound may be absent.
    Clamp(Option<f64>, Option<f64>),
    /// `np.clip` in float64 (a NaN value or bound gives NaN), rounded back to the dtype.
    ClipF64(f64, f64),
}

#[derive(Clone, Copy)]
enum Cast<T> {
    Sub(T),
    Div(T),
    Mul(T),
    Add(T),
    Clamp(Option<T>, Option<T>),
    Clip(f64, f64),
}

fn cast<T: Real>(steps: &[Step]) -> Vec<Cast<T>> {
    steps
        .iter()
        .map(|s| match *s {
            Step::Sub(v) => Cast::Sub(T::from_f64(v)),
            Step::Div(v) => Cast::Div(T::from_f64(v)),
            Step::Mul(v) => Cast::Mul(T::from_f64(v)),
            Step::Add(v) => Cast::Add(T::from_f64(v)),
            Step::Clamp(lo, hi) => Cast::Clamp(lo.map(T::from_f64), hi.map(T::from_f64)),
            Step::ClipF64(lo, hi) => Cast::Clip(lo, hi),
        })
        .collect()
}

fn run<T: Real>(steps: &[Cast<T>], mut v: T) -> T {
    for s in steps {
        v = match *s {
            Cast::Sub(a) => v - a,
            Cast::Div(a) => v / a,
            Cast::Mul(a) => v * a,
            Cast::Add(a) => v + a,
            Cast::Clamp(lo, hi) => clamp(v, lo, hi),
            Cast::Clip(lo, hi) => {
                let f = v.to_f64();
                T::from_f64(if f.is_nan() || lo.is_nan() || hi.is_nan() {
                    f64::NAN
                } else {
                    f.max(lo).min(hi)
                })
            }
        };
    }
    v
}

fn threads_for<T>(out: &[T], threads: usize) -> usize {
    if std::mem::size_of_val(out) < scoped_par::PAR_MIN_BYTES {
        1
    } else {
        threads
    }
}

/// `out[i] = steps(x[i])`.
pub fn apply<T: Real>(x: &[T], out: &mut [T], steps: &[Step], threads: usize) -> Result<()> {
    let c = cast::<T>(steps);
    let n = threads_for(out, threads);
    map_chunks(x, out, n, |s, d| {
        d.iter_mut().zip(s).for_each(|(d, &s)| *d = run(&c, s))
    })
}

/// `x[i] = steps(x[i])` in place.
pub fn apply_inplace<T: Real>(x: &mut [T], steps: &[Step], threads: usize) -> Result<()> {
    let c = cast::<T>(steps);
    let n = threads_for(x, threads);
    scoped_par::try_for_each_run(x, CHUNK, n, |_, run_| -> Result<()> {
        run_.iter_mut().for_each(|v| *v = run(&c, *v));
        Ok(())
    })
}

/// `normalize_percentile`'s NaN repair: when any element is NaN, `nan_to_num(nan=fill)` (which
/// also sends +-inf to the dtype's extremes); otherwise nothing.
pub fn nan_repair<T: Real>(x: &mut [T], fill: f64, threads: usize) -> Result<bool> {
    if !x.iter().any(|v| v.is_nan()) {
        return Ok(false);
    }
    let src = x.to_vec();
    unary_threads(
        Unary::NanToNum {
            nan: fill,
            posinf: None,
            neginf: None,
        },
        &src,
        x,
        threads,
    )?;
    Ok(true)
}

/// The log magnitude rescale of `_log_magnitude_rescale` on `(pre, 2, post)` pairs (`post == 0`:
/// interleaved complex, magnitude `hypot` without `eps`; else stacked, `sqrt(re^2 + im^2 + eps)`).
/// `inverse` is `expm1(min(m, ceiling))`, else `log1p(m)`; each pair is scaled by
/// `f(m) / max(m, eps)`.
#[allow(clippy::too_many_arguments)]
pub fn log_rescale<T: Real>(
    x: &[T],
    out: &mut [T],
    pre: usize,
    post: usize,
    eps: f64,
    inverse: Option<f64>,
    threads: usize,
) -> Result<()> {
    super::check_pairs(x.len(), out.len(), pre, post)?;
    let e = T::from_f64(eps);
    let ceil = inverse.map(T::from_f64);
    let factor = |m: T| {
        let f = match ceil {
            Some(c) => clamp(m, None, Some(c)).exp_m1(),
            None => m.ln_1p(),
        };
        f / clamp(m, Some(e), None)
    };
    let (stride, groups) = if post == 0 {
        (1, x.len() / 2)
    } else {
        (post, pre)
    };
    let n = threads_for(out, threads);
    scoped_par::try_for_each_run(
        out,
        2 * stride,
        n.min(groups.max(1)),
        |first, run_| -> Result<()> {
            for (g, o) in run_.chunks_exact_mut(2 * stride).enumerate() {
                let s = &x[(first + g) * 2 * stride..(first + g + 1) * 2 * stride];
                for j in 0..stride {
                    let (re, im) = (s[j], s[stride + j]);
                    let m = if post == 0 {
                        T::hypot(re, im)
                    } else {
                        (re * re + im * im + e).sqrt()
                    };
                    let k = factor(m);
                    o[j] = re * k;
                    o[stride + j] = im * k;
                }
            }
            Ok(())
        },
    )
}
