//! Intensity and k-space normalization: one elementwise pass ([`map::apply`], a [`Step`]
//! sequence) behind both vocabularies, the torchio-named `ZNormalization` / `RescaleIntensity`
//! (`transforms/intensity.rs`, `transforms/rescale.rs` delegate here) and the project's
//! `normalize_zscore`, `normalize_minmax`, `normalize_percentile`, `normalize_kspace_robust` and
//! their inverses (`data/transforms/normalization.py`). Each returns the statistics it used.
//!
//! Equivalence: the map is bitwise the owner's rounding sequence (scalars cast to the dtype; complex
//! data by a real scalar is torch's complex arithmetic on `v + 0i`, [`map::CStep`]: `c10::complex`'s
//! division, which every CPU capability runs scalar, and the multiply's `re v - im 0`).
//! The quantile scale is bitwise (`select::quantile_torch`). Mean and std accumulate in float64
//! (`math::reduce`) where torch's float32 `mean` sums in float32: the mean can differ by one ulp,
//! so `normalize_zscore` is within 8 eps of its output range, not bitwise. `log1p`/`expm1` are
//! libm's against torch's SLEEF (1 ulp; 4 ulp after the rescale's products). The image-domain scale carries the FFT's tolerance (`kernels::fft`).
//! Parallel over `CHUNK` pieces; every element depends on its own input only, so results do not
//! depend on the thread count. Peak memory: the output plus one magnitude array (`numel / 2`
//! for pairs) for a quantile scale, a k-space copy for the image-domain scale.

pub mod map;
pub mod scale;
pub mod stats;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_image_scale;
#[cfg(test)]
mod tests_log_rescale;
#[cfg(test)]
mod tests_step_pass;

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::math::Real;
use super::select::Ordered;
pub use map::{CStep, Step};
pub use stats::quantile_scale;

fn check_pairs(n: usize, out: usize, pre: usize, post: usize) -> Result<()> {
    let ok = if post == 0 {
        n.is_multiple_of(2) && out == n
    } else {
        n == 2 * pre * post && out == n
    };
    if !ok {
        return Err(Error::Value(format!(
            "{n} values, {out} outputs: not ({pre}, 2, {post}) pairs"
        )));
    }
    Ok(())
}

/// `(x - mean) / std` with `std + eps` (`normalize_zscore`) or, without `eps`, refused at
/// `std == 0` (`ZNormalization`; `None`, `out` untouched). Returns `(mean, std used)`.
pub fn zscore<T: Real>(
    x: &[T],
    mask: Option<&[u8]>,
    eps: Option<f64>,
    out: &mut [T],
    threads: usize,
) -> Result<Option<(T, T)>> {
    let (mean, std) = stats::mean_std(x, mask, threads)?;
    let std = match eps {
        Some(e) => std + T::from_f64(e),
        None if std == T::ZERO => return Ok(None),
        None => std,
    };
    map::apply(
        x,
        out,
        &[Step::Sub(mean.to_f64()), Step::Div(std.to_f64())],
        threads,
    )?;
    Ok(Some((mean, std)))
}

/// `normalize_minmax`: `(x - min) / (max - min) * (hi - lo) + lo`, the identity when the range
/// is below `eps`. Returns `(min, max, applied)`.
pub fn minmax<T: Real + Ordered>(
    x: &[T],
    out_range: (f64, f64),
    eps: f64,
    out: &mut [T],
    threads: usize,
) -> Result<(T, T, bool)> {
    let (lo, hi) = stats::min_max(x, threads)?;
    let range = hi - lo;
    if range < T::from_f64(eps) {
        out.copy_from_slice(x);
        return Ok((lo, hi, false));
    }
    let steps = [
        Step::Sub(lo.to_f64()),
        Step::Div(range.to_f64()),
        Step::Mul(out_range.1 - out_range.0),
        Step::Add(out_range.0),
    ];
    map::apply(x, out, &steps, threads)?;
    Ok((lo, hi, true))
}

/// The steps of `normalize_percentile` after the divide (`out_range`, `clamp`).
fn range_steps(out_range: (f64, f64), clamp: bool) -> Vec<Step> {
    let (lo, hi) = out_range;
    match (lo != 0.0 || hi != 1.0, clamp) {
        (true, c) => {
            let mut s = if c {
                vec![Step::Clamp(Some(0.0), Some(1.0))]
            } else {
                vec![]
            };
            s.extend([Step::Mul(hi - lo), Step::Add(lo)]);
            s
        }
        (false, true) => vec![Step::Clamp(Some(lo), Some(hi))],
        (false, false) => vec![],
    }
}

/// The complex steps of `normalize_percentile`: `z / scale`, then for a shifted range
/// `* (hi - lo) + lo`, which as torch computes it scales both parts and shifts the real part
/// only. `clamp` is refused: `torch.clamp` raises on complex data.
fn complex_steps(scale: f64, out_range: (f64, f64), clamp: bool) -> Result<Vec<CStep>> {
    if clamp {
        return Err(Error::Unsupported(
            "clamp on complex data (torch.clamp raises for complex); pass clamp=False".into(),
        ));
    }
    let (lo, hi) = out_range;
    let mut steps = vec![CStep::Div(scale)];
    if lo != 0.0 || hi != 1.0 {
        steps.extend([CStep::Mul(hi - lo), CStep::Add(lo)]);
    }
    Ok(steps)
}

/// `x / scale` (`complex`: `x` holds interleaved pairs, [`complex_steps`]), then the
/// `normalize_percentile` range steps and NaN repair.
#[allow(clippy::too_many_arguments)]
pub fn divide<T: Real>(
    x: &[T],
    scale: T,
    complex: bool,
    out_range: (f64, f64),
    clamp: bool,
    repair: bool,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    if complex {
        map::apply_complex(
            x,
            out,
            &complex_steps(scale.to_f64(), out_range, clamp)?,
            threads,
        )?;
    } else {
        let rest = range_steps(out_range, clamp);
        let steps: Vec<Step> = std::iter::once(Step::Div(scale.to_f64()))
            .chain(rest)
            .collect();
        map::apply(x, out, &steps, threads)?;
    }
    if repair {
        map::nan_repair(out, out_range.0, threads)?;
    }
    Ok(())
}

/// `normalize_kspace_robust` given its scale: `x / scale` into `out` (`complex`: interleaved
/// pairs), then under `log` the log magnitude rescale of `out`'s `(pre, 2, post)` pairs.
pub fn robust<T: Real>(
    x: &[T],
    scale: T,
    complex: bool,
    log: Option<(usize, usize)>,
    eps: f64,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    let Some((pre, post)) = log else {
        return divide(x, scale, complex, (0.0, 1.0), false, false, out, threads);
    };
    check_pairs(x.len(), out.len(), pre, post)?;
    robust_log_blocks(x, scale, complex, post, eps, out, threads, LOG_BLOCK)
}

/// Elements per block of the fused divide and log rescale (64 KiB of float32, cache resident).
const LOG_BLOCK: usize = 1 << 14;

/// [`robust`] with `log`, fused over blocks of whole `(2, post)` pair groups: each block is
/// divided into a per-thread scratch and log-rescaled into `out`, so no whole-output copy is taken.
/// Every element depends on its own pair only, so neither `block` nor `threads` moves a bit.
#[allow(clippy::too_many_arguments)]
fn robust_log_blocks<T: Real>(
    x: &[T],
    scale: T,
    complex: bool,
    post: usize,
    eps: f64,
    out: &mut [T],
    threads: usize,
    block: usize,
) -> Result<()> {
    let group = 2 * post.max(1);
    let unit = (block / group).max(1) * group;
    let n = scoped_par::threads_for(std::mem::size_of_val(out), threads);
    scoped_par::try_for_each_run(out, unit, n, |first, run| -> Result<()> {
        let mut tmp = vec![T::ZERO; unit.min(run.len())];
        for (k, o) in run.chunks_mut(unit).enumerate() {
            let at = (first + k) * unit;
            let t = &mut tmp[..o.len()];
            divide(
                &x[at..at + o.len()],
                scale,
                complex,
                (0.0, 1.0),
                false,
                false,
                t,
                1,
            )?;
            map::log_rescale(t, o, o.len() / group, post, eps, None, 1)?;
        }
        Ok(())
    })
}
