//! Zeroing the dropped coils of `(pre, channels, post)` data, `per_coil` channels per coil (1 for
//! complex data and a magnitude map, 2 for the interleaved real layout).
//!
//! The two owners zero differently, and each [`ZeroRule`] is bitwise its owner:
//! - [`ZeroRule::Multiply`] is `coil_subset._masked`, `data * keep` with a real weight: every
//!   element is multiplied, kept ones by 1. A complex element is multiplied as torch multiplies by
//!   `w + 0i` (`re = a w - b 0`, `im = a 0 + b w`), so a kept `inf + 1i` becomes `inf + NaN i`,
//!   a dropped NaN stays NaN and a dropped `-2 - 0i` is `0 - 0i`. All coils kept copies `x`, as the
//!   owner skips the product then.
//! - [`ZeroRule::Select`] is D50's `torch.where(dead, 0, x)`: dropped elements become `+0`, kept
//!   ones are copied.
//!
//! An optional `region` (`(pre, post)` or `(post)`, non-zero = inside) restricts the zeroing to
//! part of each dropped row: D50 `partial`'s lines from the first dead one on. Elementwise, so the
//! result does not depend on the thread count. No scratch.

use super::super::core::error::{Error, Result};
use super::super::core::half::{BF16, F16};
use super::super::core::scoped_par;
use super::super::kernels::math::elementwise::mul_real;
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroRule {
    Multiply,
    Select,
}

/// An element a 0/1 mask scales: an integer, a float, a half float or a complex float.
pub trait CoilElem: Copy + Send + Sync + 'static {
    /// `self * w` as torch computes it for a real weight `w` in {0, 1}.
    fn times(self, keep: bool) -> Self;
    const ZERO: Self;
}

macro_rules! real_elem {
    ($($t:ty),*) => {$(
        impl CoilElem for $t {
            #[inline(always)]
            fn times(self, keep: bool) -> Self {
                crate::kernels::math::canon::canon(self * if keep { 1.0 } else { 0.0 })
            }
            const ZERO: Self = 0.0;
        }
        impl CoilElem for Complex<$t> {
            #[inline(always)]
            fn times(self, keep: bool) -> Self {
                crate::kernels::math::canon::canon_c(mul_real(self, if keep { 1.0 } else { 0.0 }))
            }
            const ZERO: Self = Complex::new(0.0, 0.0);
        }
    )*};
}
real_elem!(f32, f64);

macro_rules! int_elem {
    ($($t:ty),*) => {$(
        impl CoilElem for $t {
            #[inline(always)]
            fn times(self, keep: bool) -> Self {
                if keep { self } else { 0 }
            }
            const ZERO: Self = 0;
        }
    )*};
}
int_elem!(i8, u8, i16, u16, i32, u32, i64, u64);

/// Float16 and bfloat16 multiply through float32 and round back, so a dropped NaN stays NaN.
impl CoilElem for F16 {
    #[inline(always)]
    fn times(self, keep: bool) -> Self {
        if keep {
            self
        } else {
            crate::kernels::math::canon::canon_f16(F16::from_f32(self.to_f32() * 0.0))
        }
    }
    const ZERO: Self = F16::ZERO;
}

impl CoilElem for BF16 {
    #[inline(always)]
    fn times(self, keep: bool) -> Self {
        let z = self.to_f32() * 0.0;
        match (keep, z.is_nan()) {
            (true, _) => self,
            (false, true) => crate::kernels::math::canon::BF16_NAN,
            (false, false) => BF16((z.to_bits() >> 16) as u16),
        }
    }
    const ZERO: Self = BF16(0);
}

/// `out` = `x` with the channels of coils `drop[p, coil]` zeroed by `rule` (inside `region`);
/// `x = None` zeroes `out` in place.
/// `drop` is `(pre, coils)` or `(coils)`; `region` is `(pre, post)` or `(post)`.
#[allow(clippy::too_many_arguments)]
pub fn zero_coils_threads<E: CoilElem>(
    x: Option<&[E]>,
    shape: (usize, usize, usize),
    per_coil: usize,
    drop: &[bool],
    region: Option<&[u8]>,
    rule: ZeroRule,
    out: &mut [E],
    threads: usize,
) -> Result<()> {
    let (pre, coils, post) = shape;
    let ch = coils * per_coil;
    let xl = x.map_or(out.len(), <[E]>::len);
    if per_coil == 0 || xl != pre * ch * post || out.len() != xl {
        return Err(Error::Value(format!(
            "coil data of {xl} values is not ({pre}, {ch}, {post}); out {}",
            out.len()
        )));
    }
    if drop.len() != coils && drop.len() != pre * coils {
        return Err(Error::Value(format!(
            "drop has {} entries, want {coils} or {}",
            drop.len(),
            pre * coils
        )));
    }
    if let Some(r) = region
        && r.len() != post
        && r.len() != pre * post
    {
        return Err(Error::Value(format!(
            "region has {} entries, want {post} or {}",
            r.len(),
            pre * post
        )));
    }
    if post == 0 || ch == 0 {
        return Ok(());
    }
    let shared_drop = drop.len() == coils;
    // The owner multiplies a sample only when it drops some coil.
    let any: Vec<bool> = drop
        .chunks(coils.max(1))
        .map(|d| d.iter().any(|&v| v))
        .collect();
    let bytes = 2 * std::mem::size_of_val(out);
    let t = scoped_par::threads_for(bytes, threads);
    scoped_par::try_for_each_run(out, post, t, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(post).enumerate() {
            let r = first + k;
            let (p, coil) = (r / ch, (r % ch) / per_coil);
            let dead = drop[if shared_drop { coil } else { p * coils + coil }];
            let multiply = rule == ZeroRule::Multiply && any[if shared_drop { 0 } else { p }];
            let reg = region.map(|g| {
                if g.len() == post {
                    g
                } else {
                    &g[p * post..(p + 1) * post]
                }
            });
            let Some(x) = x else {
                match (multiply, dead, reg) {
                    (false, false, _) => {}
                    (false, true, None) => row.fill(E::ZERO),
                    (false, true, Some(g)) => {
                        for (o, _) in row.iter_mut().zip(g).filter(|(_, m)| **m != 0) {
                            *o = E::ZERO;
                        }
                    }
                    (true, _, None) => row.iter_mut().for_each(|o| *o = o.times(!dead)),
                    (true, _, Some(g)) => {
                        for (o, &m) in row.iter_mut().zip(g) {
                            *o = o.times(!(dead && m != 0));
                        }
                    }
                }
                continue;
            };
            let src = &x[r * post..(r + 1) * post];
            match (multiply, dead, reg) {
                (false, false, _) => row.copy_from_slice(src),
                (false, true, None) => row.fill(E::ZERO),
                (false, true, Some(g)) => {
                    for ((o, &v), &m) in row.iter_mut().zip(src).zip(g) {
                        *o = if m != 0 { E::ZERO } else { v };
                    }
                }
                (true, _, None) => {
                    for (o, &v) in row.iter_mut().zip(src) {
                        *o = v.times(!dead);
                    }
                }
                (true, _, Some(g)) => {
                    for ((o, &v), &m) in row.iter_mut().zip(src).zip(g) {
                        *o = v.times(!(dead && m != 0));
                    }
                }
            }
        }
        Ok(())
    })
}

/// `cov * (keep[:, None] & keep[None, :])`, the owner's noise-covariance mask (Multiply rule).
pub fn mask_covariance<E: CoilElem>(cov: &[E], keep: &[bool], out: &mut [E]) -> Result<()> {
    let n = keep.len();
    if cov.len() != n * n || out.len() != n * n {
        return Err(Error::Value(format!(
            "covariance of {} values for {n} coils",
            cov.len()
        )));
    }
    if keep.iter().all(|&k| k) {
        out.copy_from_slice(cov);
        return Ok(());
    }
    for (t, (o, &v)) in out.iter_mut().zip(cov).enumerate() {
        *o = v.times(keep[t / n] && keep[t % n]);
    }
    Ok(())
}
