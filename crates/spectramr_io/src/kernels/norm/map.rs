//! The one elementwise normalization pass: a short [`Step`] sequence applied to every element,
//! each step rounding in the dtype with its scalar cast to the dtype (torch's and numpy's weak
//! Python scalars), its complex counterpart [`CStep`] on interleaved pairs, and the log magnitude
//! rescale of complex pairs.

use super::super::super::core::error::Result;
use super::super::super::core::scoped_par;
use super::super::math::Real;
use super::super::math::canon::canon;
use super::super::math::elementwise::{
    CHUNK, Unary, clamp, map_chunks, try_for_chunks, unary_threads,
};
use num_complex::Complex;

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

/// Elements per block of the step pass: each step sweeps the block (in L1) before the next runs.
const BLOCK: usize = 1024;

/// The steps over one block, one sweep per step. Each sweep is a branch-free loop that
/// vectorises, and each element still meets the steps in order with the same operations, so the
/// block is bitwise the per-element sequence (`tests_step_pass.rs`).
fn steps_block<T: Real>(steps: &[Cast<T>], d: &mut [T]) {
    for s in steps {
        match *s {
            Cast::Sub(a) => d.iter_mut().for_each(|v| *v = *v - a),
            Cast::Div(a) => d.iter_mut().for_each(|v| *v = *v / a),
            Cast::Mul(a) => d.iter_mut().for_each(|v| *v = *v * a),
            Cast::Add(a) => d.iter_mut().for_each(|v| *v = *v + a),
            Cast::Clamp(lo, hi) => d.iter_mut().for_each(|v| *v = clamp(*v, lo, hi)),
            Cast::Clip(lo, hi) if lo.is_nan() || hi.is_nan() => d.fill(T::from_f64(f64::NAN)),
            Cast::Clip(lo, hi) => d.iter_mut().for_each(|v| {
                let f = v.to_f64();
                *v = T::from_f64(if f.is_nan() { f } else { f.max(lo).min(hi) });
            }),
        }
    }
    d.iter_mut().for_each(|v| *v = canon(*v));
}

/// `out[i] = steps(x[i])`.
pub fn apply<T: Real>(x: &[T], out: &mut [T], steps: &[Step], threads: usize) -> Result<()> {
    let c = cast::<T>(steps);
    let n = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    map_chunks(x, out, n, |s, d| {
        for (s, d) in s.chunks(BLOCK).zip(d.chunks_mut(BLOCK)) {
            d.copy_from_slice(s);
            steps_block(&c, d);
        }
    })
}

/// `x[i] = steps(x[i])` in place.
pub fn apply_inplace<T: Real>(x: &mut [T], steps: &[Step], threads: usize) -> Result<()> {
    let c = cast::<T>(steps);
    let n = scoped_par::threads_for(std::mem::size_of_val(x), threads);
    scoped_par::try_for_each_run(x, CHUNK, n, |_, run_| -> Result<()> {
        run_.chunks_mut(BLOCK).for_each(|d| steps_block(&c, d));
        Ok(())
    })
}

/// One step of torch's complex arithmetic with a real operand `v + 0i` (cast to the dtype), on
/// interleaved `[re, im]` pairs: the zero products are kept, so a non-finite part reaches its
/// partner and the sign of a zero part is torch's, where scaling each part alone would differ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CStep {
    /// `z / v`: `c10::complex`'s division, `((re + im r) s, (im - re r) s)` with `r = 0 / v` and
    /// `s = 1 / (v + 0 r)`; at `v == 0` each part divided by `+0`.
    Div(f64),
    /// `z * v`: `(re v - im 0, re 0 + im v)`.
    Mul(f64),
    /// `z + v`: `(re + v, im + 0)`.
    Add(f64),
}

#[derive(Clone, Copy)]
enum CCast<T> {
    Div { zero: bool, rat: T, scl: T },
    Mul(T),
    Add(T),
}

fn ccast<T: Real>(steps: &[CStep]) -> Vec<CCast<T>> {
    steps
        .iter()
        .map(|s| match *s {
            CStep::Div(v) => {
                let c = T::from_f64(v);
                let rat = T::ZERO / c;
                CCast::Div {
                    zero: c == T::ZERO,
                    rat,
                    scl: T::ONE / (c + T::ZERO * rat),
                }
            }
            CStep::Mul(v) => CCast::Mul(T::from_f64(v)),
            CStep::Add(v) => CCast::Add(T::from_f64(v)),
        })
        .collect()
}

#[inline(always)]
fn cpair<T: Real>(steps: &[CCast<T>], [mut re, mut im]: [T; 2]) -> [T; 2] {
    let z = T::ZERO;
    for s in steps {
        (re, im) = match *s {
            CCast::Div { zero: true, .. } => (re / z, im / z),
            CCast::Div { rat, scl, .. } => ((re + im * rat) * scl, (im - re * rat) * scl),
            CCast::Mul(v) => (re * v - im * z, re * z + im * v),
            CCast::Add(v) => (re + v, im + z),
        };
    }
    [canon(re), canon(im)]
}

/// `out[k] = steps(x[k])` over the interleaved complex pairs of `x`.
pub fn apply_complex<T: Real>(
    x: &[T],
    out: &mut [T],
    steps: &[CStep],
    threads: usize,
) -> Result<()> {
    super::check_pairs(x.len(), out.len(), 0, 0)?;
    let c = ccast::<T>(steps);
    let n = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    map_chunks(x, out, n, |s, d| {
        let (s, d) = (s.as_chunks::<2>().0, d.as_chunks_mut::<2>().0);
        for (o, &p) in d.iter_mut().zip(s) {
            *o = cpair(&c, p);
        }
    })
}

/// [`apply_complex`] in place.
pub fn apply_complex_inplace<T: Real>(x: &mut [T], steps: &[CStep], threads: usize) -> Result<()> {
    super::check_pairs(x.len(), x.len(), 0, 0)?;
    let c = ccast::<T>(steps);
    let n = scoped_par::threads_for(std::mem::size_of_val(x), threads);
    try_for_chunks(x, n, |_, d| {
        for p in d.as_chunks_mut::<2>().0 {
            *p = cpair(&c, *p);
        }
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

/// Interleaved pairs as complex values.
fn complex_of<T>(p: &[[T; 2]]) -> &[Complex<T>] {
    // SAFETY: `Complex<T>` is `repr(C)` of two `T`, the layout of `[T; 2]`.
    unsafe { std::slice::from_raw_parts(p.as_ptr().cast(), p.len()) }
}

/// Pairs per pass of [`log_rescale`], held in two stack buffers (2 KiB each in float64).
const PASS: usize = 256;

/// The log magnitude rescale of `_log_magnitude_rescale` on `(pre, 2, post)` pairs (`post == 0`:
/// interleaved complex, magnitude `hypot` without `eps`; else stacked, `sqrt(re^2 + im^2 + eps)`).
/// `inverse` is `expm1(min(m, ceiling))`, else `log1p(m)`; each pair is scaled by
/// `f(m) / max(m, eps)`. Up to [`PASS`] pairs at a time run as three passes: the magnitudes, the
/// scalar libm calls, then the divide and both scales. The first and last vectorise, and each element
/// keeps the operations and their order of the fused loop, so the output is bitwise unchanged
/// (`tests_log_rescale.rs`).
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
    let (stride, groups) = if post == 0 {
        (1, x.len() / 2)
    } else {
        (post, pre)
    };
    let n = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    scoped_par::try_for_each_run(
        out,
        2 * stride,
        n.min(groups.max(1)),
        |first, run_| -> Result<()> {
            let src = &x[first * 2 * stride..first * 2 * stride + run_.len()];
            let (mut m, mut f) = ([T::ZERO; PASS], [T::ZERO; PASS]);
            if post == 0 {
                for (s, o) in src.chunks(2 * PASS).zip(run_.chunks_mut(2 * PASS)) {
                    let (s, o) = (s.as_chunks::<2>().0, o.as_chunks_mut::<2>().0);
                    let k = s.len();
                    T::magnitudes(complex_of(s), &mut m[..k]);
                    logs(&m[..k], &mut f[..k], ceil);
                    for ((o, &[re, im]), (&m, &f)) in o.iter_mut().zip(s).zip(m.iter().zip(&f)) {
                        let (q, z) = (f / clamp(m, Some(e), None), T::ZERO);
                        // torch's complex-by-real product (`CStep::Mul`), not a per-part scale.
                        *o = [canon(re * q - im * z), canon(re * z + im * q)];
                    }
                }
                return Ok(());
            }
            for (s, o) in src
                .chunks_exact(2 * stride)
                .zip(run_.chunks_exact_mut(2 * stride))
            {
                let (re, im) = s.split_at(stride);
                let (out_re, out_im) = o.split_at_mut(stride);
                let parts = out_re.chunks_mut(PASS).zip(out_im.chunks_mut(PASS));
                for (j, (out_re, out_im)) in parts.enumerate() {
                    let (a, k) = (j * PASS, out_re.len());
                    let (re, im, m, f) = (&re[a..a + k], &im[a..a + k], &mut m[..k], &mut f[..k]);
                    for i in 0..k {
                        m[i] = (re[i] * re[i] + im[i] * im[i] + e).sqrt();
                    }
                    logs(m, f, ceil);
                    let out_im = &mut out_im[..k];
                    for i in 0..k {
                        let q = f[i] / clamp(m[i], Some(e), None);
                        out_re[i] = canon(re[i] * q);
                        out_im[i] = canon(im[i] * q);
                    }
                }
            }
            Ok(())
        },
    )
}

/// The libm pass of [`log_rescale`]: `expm1(min(m, ceiling))`, else `log1p(m)`.
fn logs<T: Real>(m: &[T], f: &mut [T], ceil: Option<T>) {
    match ceil {
        Some(c) => f
            .iter_mut()
            .zip(m)
            .for_each(|(f, &m)| *f = clamp(m, None, Some(c)).exp_m1()),
        None => f.iter_mut().zip(m).for_each(|(f, &m)| *f = T::ln_1p(m)),
    }
}
