//! The host overlap-add: predictions of windows `first .. first + count` blended into an
//! accumulator the size of the unpadded volume, then divided by the summed weight. The owner's
//! padded buffers are cropped at the end, so only unpadded voxels are kept here; each voxel's sum
//! is independent of the others, so the kept values are the owner's.
//!
//! Each accumulator row `(b, c, z, y)` takes its covering windows in visiting order, which is the
//! owner's sequential `+=` order, so a call split into chunks gives the same bits as one call and
//! a row cut across threads gives the same bits on any count. The arithmetic is the owner's
//! (`Accum`, `Norm`): `acc + p * w` in the accumulator's dtype, `acc / max(count, 1e-8)` with the
//! count summed in float32.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::scoped_par::{threads_for, try_for_each_owned, try_for_each_run};
use super::super::math::Real;
use super::{COUNT_FLOOR, Plan};
use num_complex::Complex;

/// One `acc += p * w` of the owner, `w` its float32 weight.
pub trait Accum<P>: Copy + Send + Sync {
    fn accum(self, p: P, w: f32) -> Self;
}

impl Accum<f32> for f32 {
    #[inline]
    fn accum(self, p: f32, w: f32) -> f32 {
        self + p * w
    }
}

impl Accum<f64> for f64 {
    #[inline]
    fn accum(self, p: f64, w: f32) -> f64 {
        self + p * f64::from(w)
    }
}

/// The 2-D owner's float32 buffer taking a float64 prediction: `+=` adds in float64 and rounds.
impl Accum<f64> for f32 {
    #[inline]
    fn accum(self, p: f64, w: f32) -> f32 {
        (f64::from(self) + p * f64::from(w)) as f32
    }
}

/// The 3-D owner's float16 buffer: `p * w` is a float32 product (float16 times float32 promotes),
/// `+=` adds in float32 and rounds the sum to float16 (nearest even).
impl Accum<F16> for F16 {
    #[inline]
    fn accum(self, p: F16, w: f32) -> F16 {
        F16::from_f32(self.to_f32() + p.to_f32() * w)
    }
}

/// The 2-D owner's float32 buffer taking a float16 prediction: all float32.
impl Accum<F16> for f32 {
    #[inline]
    fn accum(self, p: F16, w: f32) -> f32 {
        self + p.to_f32() * w
    }
}

/// torch promotes the weight to `w + 0i` and multiplies as `c10::complex` does.
#[inline]
fn complex_mul_real<T: Real>(p: Complex<T>, w: T) -> Complex<T> {
    let z = T::ZERO;
    Complex::new(p.re * w - p.im * z, p.re * z + p.im * w)
}

impl Accum<Complex<f32>> for Complex<f32> {
    #[inline]
    fn accum(self, p: Complex<f32>, w: f32) -> Self {
        let q = complex_mul_real(p, w);
        Complex::new(self.re + q.re, self.im + q.im)
    }
}

impl Accum<Complex<f64>> for Complex<f64> {
    #[inline]
    fn accum(self, p: Complex<f64>, w: f32) -> Self {
        let q = complex_mul_real(p, f64::from(w));
        Complex::new(self.re + q.re, self.im + q.im)
    }
}

/// The owner's `acc / count.clamp(min=1e-8)`, the float32 count promoted to the acc's dtype.
pub trait Norm: Copy + Send + Sync {
    fn over(self, c: f32) -> Self;
}

impl Norm for f32 {
    #[inline]
    fn over(self, c: f32) -> f32 {
        self / c
    }
}

impl Norm for f64 {
    #[inline]
    fn over(self, c: f32) -> f64 {
        self / f64::from(c)
    }
}

/// `c10::complex`'s division by `c + 0i` (its `|c| >= |d|` branch, numpy's formula).
#[inline]
fn complex_over_real<T: Real>(a: Complex<T>, c: T) -> Complex<T> {
    let d = T::ZERO;
    let rat = d / c;
    let scl = T::ONE / (c + d * rat);
    Complex::new((a.re + a.im * rat) * scl, (a.im - a.re * rat) * scl)
}

impl Norm for Complex<f32> {
    #[inline]
    fn over(self, c: f32) -> Self {
        complex_over_real(self, c)
    }
}

impl Norm for Complex<f64> {
    #[inline]
    fn over(self, c: f32) -> Self {
        complex_over_real(self, f64::from(c))
    }
}

/// Call `f(l, origin, x0, x1)` for every window of `first .. first + count` covering row
/// `(z, y)`, in visiting order, with its column span `[x0, x1)` inside the volume.
fn covering(
    plan: &Plan,
    (z, y): (usize, usize),
    (first, count): (usize, usize),
    mut f: impl FnMut(usize, [usize; 3], usize, usize),
) {
    let [_, k1, k2] = plan.counts;
    let w = plan.size[2];
    let end = first + count;
    for kz in plan.cover(0, z) {
        for ky in plan.cover(1, y) {
            let base = (kz * k1 + ky) * k2;
            // The chunk's windows on this (kz, ky) line, as a kx range: the same order, no scan.
            let kx0 = first.saturating_sub(base).min(k2);
            let kx1 = end.saturating_sub(base).min(k2);
            for kx in kx0..kx1 {
                let l = base + kx;
                let o = [
                    kz * plan.stride[0],
                    ky * plan.stride[1],
                    kx * plan.stride[2],
                ];
                if o[2] < w {
                    f(l, o, o[2], (o[2] + plan.roi[2]).min(w));
                }
            }
        }
    }
}

/// Blend `pred` (`(count * B, C, *roi)`) of windows `first .. first + count` into `acc`
/// (`(B, C, *size)`) with `weight` (`roi`, row-major).
pub fn accumulate<A: Accum<P>, P: Copy + Send + Sync>(
    plan: &Plan,
    acc: &mut [A],
    pred: &[P],
    weight: &[f32],
    [b, c]: [usize; 2],
    (first, count): (usize, usize),
    threads: usize,
) -> Result<()> {
    plan.check_range(first, count)?;
    let (v, p) = (plan.voxels(), plan.window_voxels());
    if acc.len() != b * c * v || pred.len() != count * b * c * p || weight.len() != p {
        return Err(Error::Value(format!(
            "overlap-add: acc {} (want {}), pred {} (want {}), weight {} (want {p})",
            acc.len(),
            b * c * v,
            pred.len(),
            count * b * c * p,
            weight.len()
        )));
    }
    let [d, h, w] = plan.size;
    let [_, ph, pw] = plan.roi;
    if acc.is_empty() || count == 0 {
        return Ok(());
    }
    // Only the rows inside the chunk's bounding box are visited, one item per (b, c, z) plane, and
    // the thread count follows the chunk's work rather than the accumulator's size.
    let (lo, hi) = plan.bbox(first, count);
    let planes: Vec<(usize, &mut [A])> = acc
        .chunks_mut(h * w)
        .enumerate()
        .filter(|(q, _)| (lo[0]..hi[0]).contains(&(q % d)))
        .map(|(q, plane)| (q, &mut plane[lo[1] * w..hi[1] * w]))
        .collect();
    let t = threads_for(count * b * c * p * std::mem::size_of::<A>(), threads);
    try_for_each_owned(planes, t, |(q, run): (usize, &mut [A])| -> Result<()> {
        let (z, ch, bi) = (q % d, (q / d) % c, q / (d * c));
        for (k, row) in run.chunks_mut(w).enumerate() {
            let y = lo[1] + k;
            covering(plan, (z, y), (first, count), |l, o, x0, x1| {
                let wr = ((z - o[0]) * ph + (y - o[1])) * pw + x0 - o[2];
                let pr = (((l - first) * b + bi) * c + ch) * p + wr;
                let n = x1 - x0;
                let (dst, ps, ws) = (&mut row[x0..x1], &pred[pr..pr + n], &weight[wr..wr + n]);
                for ((a, &pv), &wv) in dst.iter_mut().zip(ps).zip(ws) {
                    *a = a.accum(pv, wv);
                }
            });
        }
        Ok(())
    })
}

/// The summed weight of every window at each unpadded voxel (`size`, row-major), in float32 and
/// visiting order as the owner's `count_buffer`.
pub fn count_plane(plan: &Plan, weight: &[f32], threads: usize) -> Result<Vec<f32>> {
    if weight.len() != plan.window_voxels() {
        return Err(Error::Value(format!(
            "weight has {} values, the window {}",
            weight.len(),
            plan.window_voxels()
        )));
    }
    let mut cnt = vec![0f32; plan.voxels()];
    let [_, h, w] = plan.size;
    let [_, ph, pw] = plan.roi;
    let t = threads_for(cnt.len() * 4, threads);
    try_for_each_run(&mut cnt, w, t, |row0, run: &mut [f32]| -> Result<()> {
        for (k, row) in run.chunks_mut(w).enumerate() {
            let (y, z) = ((row0 + k) % h, (row0 + k) / h);
            covering(plan, (z, y), (0, plan.windows()), |_, o, x0, x1| {
                let wr = ((z - o[0]) * ph + (y - o[1])) * pw + x0 - o[2];
                for (a, &wv) in row[x0..x1].iter_mut().zip(&weight[wr..]) {
                    *a += wv;
                }
            });
        }
        Ok(())
    })?;
    Ok(cnt)
}

/// `acc /= max(count, 1e-8)` in place over every `(b, c)` plane, the count from [`count_plane`].
pub fn finish<A: Norm>(plan: &Plan, acc: &mut [A], weight: &[f32], threads: usize) -> Result<()> {
    let v = plan.voxels();
    if !acc.len().is_multiple_of(v) {
        return Err(Error::Value(format!(
            "acc has {} values, not whole volumes of {v}",
            acc.len()
        )));
    }
    let cnt = count_plane(plan, weight, threads)?;
    let w = plan.size[2];
    let rows = v / w;
    let t = threads_for(std::mem::size_of_val(acc), threads);
    try_for_each_run(acc, w, t, |row0, run: &mut [A]| -> Result<()> {
        for (k, row) in run.chunks_mut(w).enumerate() {
            let cr = ((row0 + k) % rows) * w;
            for (a, &n) in row.iter_mut().zip(&cnt[cr..cr + w]) {
                *a = a.over(if n < COUNT_FLOOR { COUNT_FLOOR } else { n });
            }
        }
        Ok(())
    })
}
