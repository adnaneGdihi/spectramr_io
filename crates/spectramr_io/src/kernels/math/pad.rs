//! Crop, pad and flip as axis maps for [`gather`](super::gather). Semantics are the owner's
//! (`data/volumes/patching.py::pad_image`), which is `np.pad` for every mode except a numeric fill
//! of floating data (`F.pad`); both write the same values, so one kernel serves both.
//!
//! Index modes match numpy 2.0.2 bitwise, including pads wider than the axis (numpy iterates
//! chunk by chunk; the result is the periodic extension, period `2(n-1)` for reflect, `2n` for
//! symmetric, `n` for wrap -- pinned by goldens up to 3x the axis). A size-1 axis under reflect
//! or symmetric is replicated (numpy's "legacy" branch); extending a size-0 axis with any mode but
//! constant raises, as numpy does. Statistic modes (`maximum`, `minimum`, `mean`, `median`) are the
//! owner's, NOT numpy's: one constant, the statistic of the whole image (all channels), not
//! per-row stats (`fill.rs` computes it).

use super::super::super::core::error::{Error, Result};
use super::gather::FILL;

/// A padding mode the owner accepts and the plane implements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PadMode {
    /// A fill value; `"constant"` (numpy's default 0) and any number land here.
    Constant,
    Edge,
    Reflect,
    Symmetric,
    Wrap,
    /// The whole image's max / min as the fill (NaN when the image holds one).
    Maximum,
    Minimum,
    /// `data.float().mean()` / `torch.quantile(data.float(), 0.5)` of the whole image as the fill.
    Mean,
    Median,
}

impl PadMode {
    /// The owner's mode names; the modes it accepts but the plane does not implement raise
    /// `Unsupported` by name instead of approximating.
    pub fn parse(name: &str) -> Result<PadMode> {
        Ok(match name {
            "constant" => PadMode::Constant,
            "edge" => PadMode::Edge,
            "reflect" => PadMode::Reflect,
            "symmetric" => PadMode::Symmetric,
            "wrap" => PadMode::Wrap,
            "maximum" => PadMode::Maximum,
            "minimum" => PadMode::Minimum,
            "mean" => PadMode::Mean,
            "median" => PadMode::Median,
            "linear_ramp" | "empty" => {
                return Err(Error::Unsupported(format!(
                    "padding mode {name:?} is accepted by data/volumes/patching.py but not \
                     implemented natively (linear_ramp follows numpy's version-dependent \
                     linspace dtype rules, empty has no defined content)"
                )));
            }
            _ => {
                return Err(Error::Key(format!(
                    "Padding mode \"{name}\" not valid. Valid options are ['empty', 'edge', \
                     'wrap', 'constant', 'linear_ramp', 'maximum', 'mean', 'median', \
                     'minimum', 'reflect', 'symmetric'], a number or a function"
                )));
            }
        })
    }

    /// Modes whose padded values are one constant.
    pub fn is_fill(self) -> bool {
        matches!(
            self,
            PadMode::Constant
                | PadMode::Maximum
                | PadMode::Minimum
                | PadMode::Mean
                | PadMode::Median
        )
    }
}

/// One axis of a centred fit of `src` to `dst`, zeros where padded: the odd voxel goes AFTER the
/// kept window (`floor` before); `crop_or_pad::Plan::centred` puts it first (`ceil` before).
pub fn centred_fit_map(src: usize, dst: usize) -> Vec<isize> {
    let (start, pad) = (src.saturating_sub(dst) / 2, dst.saturating_sub(src) / 2);
    (0..dst)
        .map(|j| match (j + start).checked_sub(pad) {
            Some(k) if k < src => k as isize,
            _ => FILL,
        })
        .collect()
}

/// The source index of every output position along one axis of length `n` padded by
/// `(before, after)`; [`FILL`] where a fill mode writes its constant.
pub fn pad_map(
    n: usize,
    before: usize,
    after: usize,
    mode: PadMode,
    axis: usize,
) -> Result<Vec<isize>> {
    let total = n
        .checked_add(before)
        .and_then(|t| t.checked_add(after))
        .filter(|&t| t <= isize::MAX as usize)
        .ok_or_else(|| Error::Value(format!("axis {axis}: padding overflows")))?;
    if n == 0 && (before > 0 || after > 0) && !mode.is_fill() {
        return Err(Error::Value(format!(
            "can't extend empty axis {axis} using modes other than 'constant' or 'empty'"
        )));
    }
    let b_i = before as isize;
    let mut m = Vec::new();
    m.try_reserve_exact(total)
        .map_err(|_| Error::Value(format!("axis {axis}: cannot allocate {total} map entries")))?;
    m.extend((0..total as isize).map(|i| source_index(i - b_i, n, mode)));
    Ok(m)
}

/// The source of position `j` (counted from the axis start, negative before it) of an axis of
/// `n > 0` elements under `mode`, or [`FILL`]. This is the one boundary rule of the library:
/// scipy's `NI_ExtendLine` and ITK's mirror are this rule under a name map (`conv::boundary`).
#[inline]
pub fn source_index(j: isize, n: usize, mode: PadMode) -> isize {
    let n_i = n as isize;
    if (0..n_i).contains(&j) {
        return j;
    }
    match mode {
        PadMode::Constant
        | PadMode::Maximum
        | PadMode::Minimum
        | PadMode::Mean
        | PadMode::Median => FILL,
        PadMode::Edge => j.clamp(0, n_i - 1),
        PadMode::Reflect => reflect_index(j, n),
        PadMode::Symmetric => {
            let p = 2 * n_i;
            let r = j.rem_euclid(p);
            if r >= n_i { p - 1 - r } else { r }
        }
        PadMode::Wrap => j.rem_euclid(n_i),
    }
}

/// numpy's `reflect` (the edge is not repeated; period `2(n-1)`, a size-1 axis replicated).
#[inline]
pub fn reflect_index(j: isize, n: usize) -> isize {
    if (0..n as isize).contains(&j) {
        return j;
    }
    if n == 1 {
        return 0;
    }
    let p = 2 * (n as isize - 1);
    let r = j.rem_euclid(p);
    if r >= n as isize { p - r } else { r }
}

/// Maps for a pad of `shape` by `(before, after)` per axis.
pub fn pad_maps(
    shape: &[usize],
    widths: &[(usize, usize)],
    mode: PadMode,
) -> Result<Vec<Vec<isize>>> {
    if widths.len() != shape.len() {
        return Err(Error::Value(format!(
            "{} pad widths for a {}-D array",
            widths.len(),
            shape.len()
        )));
    }
    shape
        .iter()
        .zip(widths)
        .enumerate()
        .map(|(a, (&n, &(b, e)))| pad_map(n, b, e, mode, a))
        .collect()
}

/// Maps for the crop `start[a] .. start[a] + out[a]` of each axis.
pub fn crop_maps(shape: &[usize], start: &[usize], out: &[usize]) -> Result<Vec<Vec<isize>>> {
    if start.len() != shape.len() || out.len() != shape.len() {
        return Err(Error::Value(format!(
            "crop of a {}-D array needs {} starts and sizes, got {} and {}",
            shape.len(),
            shape.len(),
            start.len(),
            out.len()
        )));
    }
    let mut maps = Vec::with_capacity(shape.len());
    for (a, ((&n, &s), &o)) in shape.iter().zip(start).zip(out).enumerate() {
        match s.checked_add(o) {
            Some(stop) if stop <= n => maps.push((s as isize..stop as isize).collect()),
            _ => {
                return Err(Error::Index(format!(
                    "axis {a}: crop {s}..{s}+{o} outside 0..{n}"
                )));
            }
        }
    }
    Ok(maps)
}

/// Maps reversing each axis in `axes` (any order, duplicates refused).
pub fn flip_maps(shape: &[usize], axes: &[usize]) -> Result<Vec<Vec<isize>>> {
    let mut flip = vec![false; shape.len()];
    for &a in axes {
        match flip.get_mut(a) {
            Some(f) if !*f => *f = true,
            Some(_) => return Err(Error::Value(format!("axis {a} repeated in {axes:?}"))),
            None => {
                return Err(Error::Value(format!(
                    "axis {a} out of range for {} dims",
                    shape.len()
                )));
            }
        }
    }
    Ok(shape
        .iter()
        .zip(flip)
        .map(|(&n, f)| {
            let n = n as isize;
            if f {
                (0..n).rev().collect()
            } else {
                (0..n).collect()
            }
        })
        .collect())
}

/// `torch.roll` maps: output index `j` of axis `a` reads `(j - shift_a) mod n` (`shifts` one per
/// axis, 0 for an unmoved one; an empty axis stays empty).
pub fn roll_maps(shape: &[usize], shifts: &[i64]) -> Result<Vec<Vec<isize>>> {
    if shifts.len() != shape.len() {
        return Err(Error::Value(format!(
            "{} shifts for {} dims",
            shifts.len(),
            shape.len()
        )));
    }
    Ok(shape
        .iter()
        .zip(shifts)
        .map(|(&n, &s)| {
            let n = n as i64;
            (0..n)
                .map(|j| (j - s).rem_euclid(n.max(1)) as isize)
                .collect()
        })
        .collect())
}
