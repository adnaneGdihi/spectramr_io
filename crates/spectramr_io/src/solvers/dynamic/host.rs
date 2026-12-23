//! [`Ops`] on host slices, element by element over the chunks of `CpuSpace::each`.

use super::{Ops, packed};
use crate::core::error::Result;
use crate::solvers::space::{C32, Coef, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, same};
use multiversion::multiversion;

/// Packed weights as what they are.
fn reals(w: &[C32]) -> &[f32] {
    // SAFETY: `C32` is two `f32` without padding (`repr(C)`), with the alignment of one.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), 2 * w.len()) }
}

fn reals_mut(w: &mut [C32]) -> &mut [f32] {
    // SAFETY: as in `reals`.
    unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr().cast(), 2 * w.len()) }
}

fn size(z: &C32) -> f64 {
    let (re, im) = (f64::from(z.re), f64::from(z.im));
    (re * re + im * im).sqrt()
}

/// 0 below the least normal float32, whose inverse would overflow.
#[inline(always)]
fn kept(w: f64) -> f32 {
    if w >= f64::from(f32::MIN_POSITIVE) {
        w as f32
    } else {
        0.0
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn roots(over: f64, x: &[C32], w: &mut [f32]) {
    for (w, z) in w.iter_mut().zip(x) {
        let (re, im) = (f64::from(z.re), f64::from(z.im));
        *w = kept(((re * re + im * im).sqrt() * over).sqrt());
    }
}

/// `y = x / w`, 0 where `w` is.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn divide(w: &[f32], x: &[C32], y: &mut [C32]) {
    for ((y, x), &w) in y.iter_mut().zip(x).zip(w) {
        let g = if w > 0.0 { 1.0 / w } else { 0.0 };
        y.re = x.re * g;
        y.im = x.im * g;
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn weigh_add(w: &[f32], x: &[C32], k: f32, z: &[C32], y: &mut [C32]) {
    for (((y, x), z), &w) in y.iter_mut().zip(x).zip(z).zip(w) {
        y.re = w * x.re + k * z.re;
        y.im = w * x.im + k * z.im;
    }
}

impl CpuSpace<'_> {
    /// The weights of the `len` elements from `at`, of item `i`, in vectors of `n` per item.
    fn weights_at(w: &[C32], n: usize, i: usize, at: usize, len: usize) -> &[f32] {
        let from = 2 * packed(n) * i + at - i * n;
        &reals(w)[from..from + len]
    }
}

impl Ops for CpuSpace<'_> {
    fn power_weights(
        &self,
        p: f64,
        scale: &CpuScalars,
        x: &CpuVector,
        w: &mut CpuVector,
        q: &mut CpuVector,
    ) -> Result<()> {
        let (x, n) = (x.get(), self.per_item(x.get().len())?);
        same("weighted", q.get().len(), x.len())?;
        same("weights", w.get().len(), self.items() * packed(n))?;
        self.each(w.get_mut()?, |i, at, c| {
            // Two weights to an element; the last may be padding.
            let from = 2 * (at - i * packed(n));
            let c = reals_mut(c);
            let part = &x[i * n + from..i * n + n.min(from + c.len())];
            let s = scale.at(i);
            let over = if s > 0.0 { 1.0 / s } else { 0.0 };
            if p == 0.5 {
                roots(over, part, c);
            } else {
                let of = |z| kept((size(z) * over).powf(p));
                c.iter_mut().zip(part).for_each(|(w, z)| *w = of(z));
            }
        })?;
        let w = w.get();
        self.each(q.get_mut()?, |i, at, c| {
            divide(Self::weights_at(w, n, i, at, c.len()), &x[at..], c);
        })
    }

    fn weigh_add(
        &self,
        w: &CpuVector,
        x: &CpuVector,
        k: Coef<CpuScalars>,
        z: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let (w, x, z, n) = (w.get(), x.get(), z.get(), self.per_item(x.get().len())?);
        same("weighted", y.get().len(), x.len())?;
        same("weighted", z.len(), x.len())?;
        same("weights", w.len(), self.items() * packed(n))?;
        self.each(y.get_mut()?, |i, at, c| {
            let w = Self::weights_at(w, n, i, at, c.len());
            weigh_add(w, &x[at..], k.at(i) as f32, &z[at..], c);
        })
    }

    fn seed(&self, limit: &CpuScalars, z: &CpuVector, x: &mut CpuVector) -> Result<()> {
        let z = z.get();
        same("seeded", z.len(), x.get().len())?;
        self.each(x.get_mut()?, |i, at, c| {
            let limit = limit.at(i);
            for (x, z) in c.iter_mut().zip(&z[at..]) {
                if size(x) <= limit {
                    *x = *z;
                }
            }
        })
    }

    fn share(&self, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let (x, n) = (x.get(), self.per_item(y.get().len())?);
        let one = x.len() == n;
        if !one {
            same("shared", x.len(), y.get().len())?;
        }
        self.each(y.get_mut()?, |i, at, c| {
            let from = if one { at - i * n } else { at };
            c.copy_from_slice(&x[from..from + c.len()]);
        })
    }
}
