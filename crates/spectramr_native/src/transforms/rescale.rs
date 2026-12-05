//! `RescaleIntensity.rescale` of `data/volumes/rescale.py` on a float32 / float64 volume, in the
//! owner's numpy rounding sequence.
//!
//! The cut-offs are `np.percentile` of all voxels or the masked ones (`kernels::select::
//! percentile_numpy`, float64); `np.clip` runs in float64 and rounds back to the dtype; the
//! input range is the clipped array's min and max (`kernels::select::min_max`) or the given
//! `in_min_max`; then `-= in_min`, `/= in_range`, `*= out_max - out_min`, `+= out_min`, each one
//! rounding in the dtype with the scalar cast to it (numpy's weak Python scalars). Bitwise. The
//! clip and the four steps run on `kernels::norm::map`, the one normalization pass.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::kernels::norm::{Step, map, stats};
use super::super::kernels::select::{Ordered, RankReal, min_max_by_threads, percentile_numpy};

/// Why a rescale left the image unchanged (the owner warns and returns the input).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rescaled {
    Done,
    EmptyMask,
    Constant,
}

/// Rescale `x` into `out` (same length) on `threads`; `mask` selects the statistics' voxels.
/// The element passes split across threads and the min/max merges in order, so the result does
/// not depend on `threads`.
#[allow(clippy::too_many_arguments)]
pub fn rescale<T: Real + RankReal + Ordered>(
    x: &[T],
    mask: Option<&[u8]>,
    percentiles: [f64; 2],
    in_min_max: Option<(f64, f64)>,
    out_min_max: (f64, f64),
    out: &mut [T],
    threads: usize,
) -> Result<Rescaled> {
    if out.len() != x.len() || mask.is_some_and(|m| m.len() != x.len()) {
        return Err(Error::Value(format!(
            "{} voxels, {} outputs, mask of {:?}",
            x.len(),
            out.len(),
            mask.map(<[u8]>::len)
        )));
    }
    let values = stats::selected(x, mask)?;
    if values.is_empty() {
        return Ok(Rescaled::EmptyMask);
    }
    let mut cut = [0.0; 2];
    percentile_numpy(&values, &percentiles, &mut cut)?;
    let clip = Step::ClipF64(cut[0], cut[1]);
    let tail = |lo: f64, range: f64| {
        [
            Step::Sub(lo),
            Step::Div(range),
            Step::Mul(out_min_max.1 - out_min_max.0),
            Step::Add(out_min_max.0),
        ]
    };
    match in_min_max {
        Some((lo, hi)) => {
            if <T as Real>::from_f64(hi - lo) == <T as Real>::ZERO {
                return Ok(Rescaled::Constant);
            }
            let steps: Vec<Step> = std::iter::once(clip).chain(tail(lo, hi - lo)).collect();
            map::apply(x, out, &steps, threads)?;
        }
        None => {
            map::apply(x, out, &[clip], threads)?;
            let (lo, hi) = min_max_by_threads(out, threads, |v| v)
                .ok_or_else(|| Error::Value("min/max of an empty array".into()))?;
            let range = hi - lo;
            if range == <T as Real>::ZERO {
                return Ok(Rescaled::Constant);
            }
            map::apply_inplace(
                out,
                &tail(<T as Real>::to_f64(lo), <T as Real>::to_f64(range)),
                threads,
            )?;
        }
    }
    Ok(Rescaled::Done)
}
