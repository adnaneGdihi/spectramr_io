//! Whole-array reductions (sum, mean, std, min, max) and RSS across a coil axis.
//!
//! Summation order is FIXED, so a result does not depend on the thread count or the batch split:
//! the input is cut into [`BLOCK`]-element leaves at fixed offsets; a leaf is summed in 8
//! interleaved lanes (lane `i % 8`) combined as `((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7))`; the leaf
//! sums are combined pairwise, level by level (`p[2i] + p[2i+1]`, an odd tail carried up). Every
//! accumulator is float64, also for float32 input (no float32 cascade), and the result is rounded
//! to the input dtype once. Threads only decide which leaves a thread computes.
//! Equivalence to torch is therefore NOT bitwise: torch's float32 `sum` cascades in float32 with
//! its own vector lanes. The measured difference is in `native/README.md` and bounded in
//! `test_math.py`. `std` is two-pass (mean, then the squared deviations from it, both in this
//! order); torch uses Welford. Both normalisations are named: [`Ddof::Unbiased`] is torch's
//! default (`n - 1`), [`Ddof::Population`] numpy's default (`n`). Torch's edge cases are kept:
//! sum of nothing is 0, mean and std of too few elements are NaN, min / max of nothing raise,
//! and a NaN anywhere makes min / max NaN.
//!
//! RSS is the data layer's coil combine (`kspace_coil_transforms.py`, `coil_sensitivity.py`):
//! `sqrt(sum_c |x_c|^2)`, `|x|` torch's complex abs, `|x|^2` one multiply, the coil sum in coil
//! order in the dtype itself. That is the order torch reduces a non-innermost dim in.
//!
//! Peak memory: whole-array reductions hold `ceil(n / BLOCK)` float64 leaf sums (n / 512 bytes,
//! 0.05 % of a float32 input); RSS holds nothing beyond its output.

use super::super::super::core::dtype::Sample;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::limits::try_zeroed;
use super::super::super::core::scoped_par;
use super::super::select;
use super::Real;
use super::elem::Elem;
use super::elementwise::CHUNK;
use multiversion::multiversion;
use num_complex::Complex;
use std::ops::Add;

/// Leaf size: 32 KiB of float64, an L1-resident unit.
pub const BLOCK: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ddof {
    /// `n - 1`: torch's `std()` default (`unbiased=True`).
    Unbiased,
    /// `n`: numpy's `std()` default (`ddof=0`).
    Population,
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn leaf_sum<T: Real>(x: &[T], center: f64, square: bool) -> f64 {
    let mut l = [0f64; 8];
    let (body, tail) = x.as_chunks::<8>();
    for c in body {
        for (acc, &v) in l.iter_mut().zip(c) {
            let d = v.to_f64() - center;
            *acc += if square { d * d } else { d };
        }
    }
    for (acc, &v) in l.iter_mut().zip(tail) {
        let d = v.to_f64() - center;
        *acc += if square { d * d } else { d };
    }
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// [`leaf_sum`]'s lanes and lane combination on complex values, Re and Im each in float64.
fn leaf_sum_complex<T: Real>(x: &[Complex<T>]) -> Complex<f64> {
    let mut l = [Complex::<f64>::default(); 8];
    for (i, z) in x.iter().enumerate() {
        l[i % 8] += Complex::new(z.re.to_f64(), z.im.to_f64());
    }
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// Pairwise, level by level, in place.
fn combine<A: Copy + Default + Add<Output = A>>(p: &mut Vec<A>) -> A {
    while p.len() > 1 {
        let half = p.len().div_ceil(2);
        for i in 0..half {
            p[i] = if 2 * i + 1 < p.len() {
                p[2 * i] + p[2 * i + 1]
            } else {
                p[2 * i]
            };
        }
        p.truncate(half);
    }
    p.first().copied().unwrap_or_default()
}

fn leaves<T: Sync, A: Sample + Send>(
    x: &[T],
    threads: usize,
    f: impl Fn(&[T]) -> A + Sync,
) -> Result<Vec<A>> {
    let mut p = try_zeroed::<A>(x.len().div_ceil(BLOCK), "the leaf sums")?;
    scoped_par::try_for_each_run(&mut p, 1, threads, |first, run| -> Result<()> {
        for (k, o) in run.iter_mut().enumerate() {
            let s = (first + k) * BLOCK;
            *o = f(&x[s..(s + BLOCK).min(x.len())]);
        }
        Ok(())
    })?;
    Ok(p)
}

/// Sum in float64 with the fixed tree.
pub fn sum_f64<T: Real>(x: &[T], threads: usize) -> Result<f64> {
    Ok(combine(&mut leaves(x, threads, |b| {
        leaf_sum(b, 0.0, false)
    })?))
}

/// [`leaf_sum`]'s eight lanes over [`Elem::norm_sq_f64`].
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn leaf_sum_sq<M: Elem>(x: &[M]) -> f64 {
    let mut l = [0f64; 8];
    let (body, tail) = x.as_chunks::<8>();
    for c in body {
        for (acc, &v) in l.iter_mut().zip(c) {
            *acc += v.norm_sq_f64();
        }
    }
    for (acc, &v) in l.iter_mut().zip(tail) {
        *acc += v.norm_sq_f64();
    }
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// Sum of `|x|^2` in float64 with the fixed tree: `re^2 + im^2` in eight float64 lanes, within
/// float32 rounding of squaring the float32 `|x|`. A leaf whose sum is not finite is summed again
/// from [`Elem::magnitude`] (hypot semantics: `|inf + nan j| = inf`).
pub fn sum_sq_f64<M: Elem>(x: &[M], threads: usize) -> Result<f64> {
    Ok(combine(&mut leaves(x, threads, |b| {
        let s = leaf_sum_sq(b);
        if s.is_finite() {
            return s;
        }
        b.iter().fold(0.0, |s, z| {
            let m = z.magnitude().to_f64();
            s + m * m
        })
    })?))
}

pub fn sum<T: Real>(x: &[T], threads: usize) -> Result<T> {
    Ok(T::from_f64(sum_f64(x, threads)?))
}

pub fn mean<T: Real>(x: &[T], threads: usize) -> Result<T> {
    Ok(T::from_f64(sum_f64(x, threads)? / x.len() as f64))
}

/// Complex mean: Re and Im summed in float64 with the fixed tree, each rounded once.
pub fn mean_complex<T: Real>(x: &[Complex<T>], threads: usize) -> Result<Complex<T>> {
    let s = combine(&mut leaves(x, threads, leaf_sum_complex)?) / x.len() as f64;
    Ok(Complex::new(T::from_f64(s.re), T::from_f64(s.im)))
}

pub fn std<T: Real>(x: &[T], ddof: Ddof, threads: usize) -> Result<T> {
    let n = x.len() as f64;
    let dof = match ddof {
        Ddof::Unbiased => n - 1.0,
        Ddof::Population => n,
    };
    if dof <= 0.0 {
        return Ok(T::from_f64(f64::NAN));
    }
    let m = sum_f64(x, threads)? / n;
    let ss = combine(&mut leaves(x, threads, |b| leaf_sum(b, m, true))?);
    Ok(T::from_f64((ss / dof).sqrt()))
}

fn extreme<T: Real>(x: &[T], threads: usize, want_max: bool) -> Result<T> {
    if x.is_empty() {
        let name = if want_max { "max" } else { "min" };
        return Err(Error::Value(format!(
            "{name}(): Expected reduction dim to be specified for input.numel() == 0"
        )));
    }
    let (lo, hi) =
        select::min_max_by_threads(x, threads, |v: T| v.to_f64()).expect("x is not empty");
    Ok(if want_max { hi } else { lo })
}

pub fn min<T: Real>(x: &[T], threads: usize) -> Result<T> {
    extreme(x, threads, false)
}

pub fn max<T: Real>(x: &[T], threads: usize) -> Result<T> {
    extreme(x, threads, true)
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add_squares<R: Real>(acc: &mut [R], m: &[R]) {
    for (a, &m) in acc.iter_mut().zip(m) {
        *a = *a + m * m;
    }
}

/// `acc += |src|^2`, the magnitudes taken a block at a time by [`Elem::magnitudes`].
fn accumulate<M: Elem>(acc: &mut [M::R], src: &[M]) {
    let mut m = [M::R::ZERO; 256];
    for (a, z) in acc.chunks_mut(256).zip(src.chunks(256)) {
        let m = &mut m[..z.len()];
        M::magnitudes(z, m);
        add_squares(a, m);
    }
}

/// torch's outer-dimension sum: rows in groups of 16 summed in order, the group sums added in
/// order (bitwise against `torch.sum(dim=0)` from 1 to 100 coils).
pub const COIL_GROUP: usize = 16;

/// `dst[pre, post] = sqrt(sum_c |src[pre, c, post]|^2)` for `shape = (pre, c, post)` around
/// `axis`; `dst` holds `pre * post` elements (keepdim is a reshape the caller makes).
pub fn rss_threads<M: Elem>(
    src: &[M],
    shape: &[usize],
    axis: usize,
    dst: &mut [M::R],
    threads: usize,
) -> Result<()> {
    rss_eps_threads(src, shape, axis, M::R::ZERO, dst, threads)
}

/// [`rss_threads`] with `eps` added under the root, `sqrt(sum + eps)`; `eps = 0` is bitwise it.
pub fn rss_eps_threads<M: Elem>(
    src: &[M],
    shape: &[usize],
    axis: usize,
    eps: M::R,
    dst: &mut [M::R],
    threads: usize,
) -> Result<()> {
    if axis >= shape.len() {
        return Err(Error::Value(format!(
            "axis {axis} out of range for {} dims",
            shape.len()
        )));
    }
    let n = super::super::super::core::shape::numel(shape, 1)?;
    let (pre, c) = (shape[..axis].iter().product::<usize>(), shape[axis]);
    let post: usize = shape[axis + 1..].iter().product();
    if src.len() != n || dst.len() != pre * post {
        return Err(Error::Value(format!(
            "shape {shape:?}: input {} (want {n}), output {} (want {})",
            src.len(),
            dst.len(),
            pre * post
        )));
    }
    if dst.is_empty() {
        return Ok(());
    }
    scoped_par::try_for_each_run(dst, CHUNK, threads, |first, run| -> Result<()> {
        let mut part = if c > COIL_GROUP {
            vec![M::R::ZERO; run.len().min(CHUNK)]
        } else {
            Vec::new()
        };
        let mut f = first * CHUNK;
        let end = f + run.len();
        while f < end {
            let (p, q) = (f / post, f % post);
            let len = (post - q).min(end - f).min(CHUNK);
            let acc = &mut run[f - first * CHUNK..f - first * CHUNK + len];
            let row = |k: usize| (p * c + k) * post + q;
            acc.fill(M::R::ZERO);
            for k in 0..c.min(COIL_GROUP) {
                accumulate::<M>(acc, &src[row(k)..row(k) + len]);
            }
            for g in (COIL_GROUP..c).step_by(COIL_GROUP) {
                let part = &mut part[..len];
                part.fill(M::R::ZERO);
                for k in g..(g + COIL_GROUP).min(c) {
                    accumulate::<M>(part, &src[row(k)..row(k) + len]);
                }
                for (a, &b) in acc.iter_mut().zip(part.iter()) {
                    *a = *a + b;
                }
            }
            for a in acc.iter_mut() {
                *a = (*a + eps).sqrt();
            }
            f += len;
        }
        Ok(())
    })
}

pub fn rss_into<M: Elem>(src: &[M], shape: &[usize], axis: usize, dst: &mut [M::R]) -> Result<()> {
    rss_threads(src, shape, axis, dst, scoped_par::threads()?)
}
