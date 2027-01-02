//! `field_contrast`'s final stage: `x` times the contrast ratio, each sample then rescaled to keep
//! its summed magnitude over the object support.
//!
//! Per sample, block by block of [`SUM_BLOCK`] elements through a stack scratch (no full-size
//! magnitude plane): the peak `|x|`, then the support mask and `Σ |x|` over it, then `y = x r` and
//! `Σ |y|` over the mask in the same pass, then the scale. A sample whose `x` or ratio holds a
//! non-finite value takes the ratio as one plane-wide multiply first (`mul_field_threads`, the
//! previous order and NaN signs). The sums are float64 per block, blocks added in order, so the
//! result does not depend on the thread count.

use super::super::core::error::Result;
use super::super::core::scoped_par;
use super::super::kernels::math::cscale::finite;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::{mul_field_threads, scale_by, try_for_chunks};
use super::Ctx;
use super::field_contrast::clamp_min;

const SUM_BLOCK: usize = 4096;

/// `x` times the ratio (`(B', C', H, W)`, `B'` = `bm` 1 or B, `C'` 1 or C), each sample then scaled so `Σ |y|` over `x`'s
/// support (`|x| > 0.1 max |x|`) equals `Σ |x|`; `mags` fills `|v|` of one block.
pub(super) fn rescale<T: Elem>(
    ctx: &Ctx,
    buf: &mut [T],
    (ratio, bm): (&[f32], usize),
    mags: impl Fn(&[T], &mut [f32], usize) -> Result<()> + Sync,
) -> Result<()> {
    let [_, c, h, w] = ctx.shape;
    let (n, t) = (h * w, ctx.threads);
    let per = (c * n).max(1);
    let cm = ratio.len() / (bm * n).max(1);
    let mut mask = vec![0u8; per];
    for (s, z) in buf.chunks_mut(per).enumerate() {
        let r = &ratio[s % bm * cm * n..][..cm * n];
        let peak = peak(z, t, &mags)?;
        let cut = 0.1f32 * peak;
        let sum_x = block_sums(&mut mask, t, |at, m, a| {
            mags(&z[at..at + m.len()], a, 1)?;
            m.iter_mut()
                .zip(a.iter())
                .for_each(|(m, &a)| *m = u8::from(a > cut));
            Ok(masked(a, m))
        })? as f32;
        let fused = peak.is_finite() && finite(r);
        if !fused {
            mul_field_threads(None, r, n, z, t)?;
        }
        let zp = SharedMut(z.as_mut_ptr(), z.len());
        let sum_y = block_sums(&mut mask, t, |at, m, a| {
            // SAFETY: each block owns `z[at..at + m.len()]`, disjoint across blocks.
            let y = unsafe { zp.slice(at, m.len()) };
            if fused {
                times_ratio(y, at, r, n, cm);
            }
            mags(y, a, 1)?;
            Ok(masked(a, m))
        })? as f32;
        let scale = sum_x / clamp_min(sum_y, f32::MIN_POSITIVE);
        try_for_chunks(z, t, |_, z| {
            z.iter_mut().for_each(|v| *v = v.scale(scale).canon());
            Ok(())
        })?;
    }
    Ok(())
}

/// `y *= r` for the block starting at element `at` of its sample, cut at the coil planes.
fn times_ratio<T: Elem>(y: &mut [T], at: usize, r: &[f32], n: usize, cm: usize) {
    let mut i = 0;
    while i < y.len() {
        let (k, p) = ((at + i) / n, (at + i) % n);
        let len = (n - p).min(y.len() - i);
        let off = if cm > 1 { k * n } else { 0 } + p;
        scale_by(&mut y[i..i + len], &r[off..off + len]);
        i += len;
    }
}

/// The sample's peak `|x|` (NaN once any `|x|` is NaN, as `min_max_by`), 0 when empty.
fn peak<T: Elem>(
    z: &[T],
    t: usize,
    mags: &(impl Fn(&[T], &mut [f32], usize) -> Result<()> + Sync),
) -> Result<f32> {
    let mut parts = vec![f32::NEG_INFINITY; z.len().div_ceil(SUM_BLOCK)];
    let t = scoped_par::threads_for(std::mem::size_of_val(z), t);
    scoped_par::try_for_each_run(&mut parts, 1, t, |first, run| -> Result<()> {
        let mut a = [0f32; SUM_BLOCK];
        for (k, p) in run.iter_mut().enumerate() {
            let at = (first + k) * SUM_BLOCK;
            let y = &z[at..z.len().min(at + SUM_BLOCK)];
            mags(y, &mut a[..y.len()], 1)?;
            *p = a[..y.len()].iter().fold(f32::NEG_INFINITY, |m, &v| {
                if m.is_nan() || v.is_nan() {
                    f32::NAN
                } else {
                    m.max(v)
                }
            });
        }
        Ok(())
    })?;
    Ok(match parts.iter().any(|p| p.is_nan()) {
        true => f32::NAN,
        false => parts.iter().copied().fold(0f32, f32::max),
    })
}

/// `Σ f(at, mask block, scratch)` over the mask's [`SUM_BLOCK`] blocks, in block order.
fn block_sums(
    mask: &mut [u8],
    t: usize,
    f: impl Fn(usize, &mut [u8], &mut [f32]) -> Result<f64> + Sync,
) -> Result<f64> {
    let t = scoped_par::threads_for(8 * mask.len(), t);
    let mut parts: Vec<(f64, &mut [u8])> = mask.chunks_mut(SUM_BLOCK).map(|m| (0.0, m)).collect();
    scoped_par::try_for_each_run(&mut parts, 1, t, |first, run| -> Result<()> {
        let mut a = [0f32; SUM_BLOCK];
        for (k, (p, m)) in run.iter_mut().enumerate() {
            let len = m.len();
            *p = f((first + k) * SUM_BLOCK, m, &mut a[..len])?;
        }
        Ok(())
    })?;
    Ok(parts.iter().map(|p| p.0).sum::<f64>())
}

/// `Σ a m` over one block in float64.
fn masked(a: &[f32], m: &[u8]) -> f64 {
    a.iter()
        .zip(m)
        .map(|(&a, &m)| f64::from(a * f32::from(m)))
        .sum()
}

/// A sample buffer shared by blocks that each write only their own range.
struct SharedMut<T>(*mut T, usize);

// SAFETY: blocks touch disjoint ranges (`slice`'s contract).
unsafe impl<T: Send> Sync for SharedMut<T> {}

impl<T> SharedMut<T> {
    /// # Safety
    /// No two live slices overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, at: usize, len: usize) -> &mut [T] {
        assert!(at + len <= self.1);
        // SAFETY: in bounds (asserted); disjointness is the caller's.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
}
