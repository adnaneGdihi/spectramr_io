//! `RescaleIntensity.rescale` of `data/volumes/rescale.py` on a float32 / float64 volume, in the
//! owner's numpy rounding sequence.
//!
//! The cut-offs are `np.percentile` of all voxels or the masked ones (`kernels::select::
//! percentile_numpy`, float64); `np.clip` runs in float64 and rounds back to the dtype; the
//! input range is the clipped array's min and max (`kernels::select::min_max`) or the given
//! `in_min_max`; then `-= in_min`, `/= in_range`, `*= out_max - out_min`, `+= out_min`, each one
//! rounding in the dtype with the scalar cast to it (numpy's weak Python scalars). Bitwise.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::{CHUNK, map_chunks};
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
    let masked: Vec<T>;
    let values = match mask {
        None => x,
        Some(m) => {
            masked = x
                .iter()
                .zip(m)
                .filter(|(_, k)| **k != 0)
                .map(|(v, _)| *v)
                .collect();
            &masked
        }
    };
    if values.is_empty() {
        return Ok(Rescaled::EmptyMask);
    }
    let mut cut = [0.0; 2];
    percentile_numpy(values, &percentiles, &mut cut)?;
    // np.clip in float64, NaN of the value or of either bound propagating, rounded to the dtype.
    let clip = |v: T| {
        let v = <T as Real>::to_f64(v);
        <T as Real>::from_f64(if v.is_nan() || cut[0].is_nan() || cut[1].is_nan() {
            f64::NAN
        } else {
            v.max(cut[0]).min(cut[1])
        })
    };
    let threads = if std::mem::size_of_val(out) < scoped_par::PAR_MIN_BYTES {
        1
    } else {
        threads
    };
    let (in_min, in_range) = match in_min_max {
        Some((lo, hi)) => (<T as Real>::from_f64(lo), <T as Real>::from_f64(hi - lo)),
        None => {
            map_chunks(x, out, threads, |s, d| {
                for (d, &s) in d.iter_mut().zip(s) {
                    *d = clip(s);
                }
            })?;
            let (lo, hi) = min_max_by_threads(out, threads, |v| v)
                .ok_or_else(|| Error::Value("min/max of an empty array".into()))?;
            (lo, hi - lo)
        }
    };
    if in_range == <T as Real>::ZERO {
        return Ok(Rescaled::Constant);
    }
    let scale = <T as Real>::from_f64(out_min_max.1 - out_min_max.0);
    let shift = <T as Real>::from_f64(out_min_max.0);
    let map = |o: T| ((o - in_min) / in_range) * scale + shift;
    if in_min_max.is_some() {
        map_chunks(x, out, threads, |s, d| {
            for (d, &s) in d.iter_mut().zip(s) {
                *d = map(clip(s));
            }
        })?;
    } else {
        scoped_par::try_for_each_run(out, CHUNK, threads, |_, run| -> Result<()> {
            for o in run.iter_mut() {
                *o = map(*o);
            }
            Ok(())
        })?;
    }
    Ok(Rescaled::Done)
}
