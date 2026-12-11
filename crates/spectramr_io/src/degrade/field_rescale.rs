//! `field_contrast`'s final stage: `x` times the contrast ratio, each sample then rescaled to keep
//! its summed magnitude over the object support.

use super::super::core::error::Result;
use super::super::core::scoped_par;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::elementwise::{mul_field_threads, try_for_chunks};
use super::super::kernels::select::min_max_by_threads;
use super::Ctx;
use super::field_contrast::clamp_min;

/// `x` times the ratio (`(B, C', H, W)`, `C'` 1 or C), each sample then scaled so `Σ |y|` over `x`'s
/// support (`|x| > 0.1 max |x|`) equals `Σ |x|`; `mags` fills `|v|`, the sums are [`masked`]'s.
pub(super) fn rescale<T: Elem>(
    ctx: &Ctx,
    buf: &mut [T],
    ratio: &[f32],
    mags: impl Fn(&[T], &mut [f32], usize) -> Result<()> + Sync,
) -> Result<()> {
    let [_, c, h, w] = ctx.shape;
    let (per, t) = ((c * h * w).max(1), ctx.threads);
    let mut support = vec![0u8; buf.len()];
    let mut sum_x = Vec::new();
    {
        let mut mag = vec![0f32; buf.len()];
        mags(buf, &mut mag, t)?;
        for (a, m) in mag.chunks(per).zip(support.chunks_mut(per)) {
            let peak = min_max_by_threads(a, t, |v: f32| v.abs()).map_or(0.0, |(_, hi)| hi.abs());
            let cut = 0.1f32 * peak;
            let mut parts: Vec<(f64, &mut [u8])> =
                m.chunks_mut(SUM_BLOCK).map(|m| (0.0, m)).collect();
            scoped_par::try_for_each_run(&mut parts, 1, t, |first, run| -> Result<()> {
                for (k, (p, m)) in run.iter_mut().enumerate() {
                    let a = &a[(first + k) * SUM_BLOCK..][..m.len()];
                    m.iter_mut()
                        .zip(a)
                        .for_each(|(m, &a)| *m = u8::from(a > cut));
                    *p = masked(a, m);
                }
                Ok(())
            })?;
            sum_x.push(parts.iter().map(|p| p.0).sum::<f64>() as f32);
        }
    }
    mul_field_threads(None, ratio, h * w, buf, t)?;
    for ((z, m), &sx) in buf.chunks_mut(per).zip(support.chunks(per)).zip(&sum_x) {
        // |y| block by block into a stack scratch, never a full-size buffer.
        let mut parts = vec![0f64; z.len().div_ceil(SUM_BLOCK)];
        let y = &*z;
        scoped_par::try_for_each_run(&mut parts, 1, t, |first, run| -> Result<()> {
            let mut a = [0f32; SUM_BLOCK];
            for (k, p) in run.iter_mut().enumerate() {
                let at = (first + k) * SUM_BLOCK;
                let y = &y[at..y.len().min(at + SUM_BLOCK)];
                mags(y, &mut a[..y.len()], 1)?;
                *p = masked(&a[..y.len()], &m[at..]);
            }
            Ok(())
        })?;
        let scale = sx / clamp_min(parts.iter().sum::<f64>() as f32, f32::MIN_POSITIVE);
        try_for_chunks(z, t, |_, z| {
            z.iter_mut().for_each(|v| *v = v.scale(scale));
            Ok(())
        })?;
    }
    Ok(())
}

/// `Σ a m` over one block in float64; blocks are summed in order, so no thread count dependence.
fn masked(a: &[f32], m: &[u8]) -> f64 {
    a.iter()
        .zip(m)
        .map(|(&a, &m)| f64::from(a * f32::from(m)))
        .sum()
}

const SUM_BLOCK: usize = 4096;
