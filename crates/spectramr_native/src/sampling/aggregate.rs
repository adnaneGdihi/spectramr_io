//! `GridAggregator`'s writes (`data/volumes/aggregator.py`) into a caller-owned `(C, X, Y, Z)`
//! output: crop mode pastes the inner part of each patch, average and Hann modes add each patch
//! (times the window) and the weight into the output and its weight map. Patches are applied in
//! order, element by element, so the result is the owner's bit for bit.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;

/// Where crop mode writes one patch: `(src_lo, src_hi, dst_lo)` per axis. Half the overlap is
/// dropped from each side, except at a volume border that was not padded (`_crop_patch`).
pub fn crop_box(
    location: [usize; 6],
    overlap: [usize; 3],
    spatial: [usize; 3],
    padded: bool,
    patch: [usize; 3],
) -> Result<([usize; 3], [usize; 3], [usize; 3])> {
    let mut lo = [0; 3];
    let mut hi = [0; 3];
    let mut dst = [0; 3];
    for a in 0..3 {
        let half = overlap[a] / 2;
        let ini = if padded || location[a] > 0 { half } else { 0 };
        let fin = if padded || location[a + 3] != spatial[a] {
            half
        } else {
            0
        };
        if ini + fin > patch[a] {
            return Err(Error::Runtime(format!(
                "a patch of {} voxels on axis {a} cannot drop {ini} + {fin} overlap voxels",
                patch[a]
            )));
        }
        (lo[a], hi[a], dst[a]) = (ini, patch[a] - fin, location[a] + ini);
    }
    Ok((lo, hi, dst))
}

fn check_box(out: [usize; 4], dst: [usize; 3], size: [usize; 3]) -> Result<()> {
    if (0..3).any(|a| dst[a] + size[a] > out[a + 1]) {
        return Err(Error::Runtime(format!(
            "a {size:?} block at {dst:?} does not fit the output {:?}",
            &out[1..]
        )));
    }
    Ok(())
}

/// `out[:, dst + (0..hi - lo)] = patch[:, lo..hi]` for a `(C, px, py, pz)` patch.
pub fn paste<T: Copy>(
    out: &mut [T],
    out_shape: [usize; 4],
    patch: &[T],
    patch_shape: [usize; 4],
    (lo, hi, dst): ([usize; 3], [usize; 3], [usize; 3]),
) -> Result<()> {
    let size = [0, 1, 2].map(|a| hi[a] - lo[a]);
    check_box(out_shape, dst, size)?;
    if patch_shape[0] != out_shape[0] {
        return Err(Error::Runtime(format!(
            "a {}-channel patch into a {}-channel output",
            patch_shape[0], out_shape[0]
        )));
    }
    let [_, ox, oy, oz] = out_shape;
    let [_, px, py, pz] = patch_shape;
    for c in 0..out_shape[0] {
        for x in 0..size[0] {
            for y in 0..size[1] {
                let s = ((c * px + lo[0] + x) * py + lo[1] + y) * pz + lo[2];
                let d = ((c * ox + dst[0] + x) * oy + dst[1] + y) * oz + dst[2];
                out[d..d + size[2]].copy_from_slice(&patch[s..s + size[2]]);
            }
        }
    }
    Ok(())
}

/// Crop mode over a batch: [`paste`] each `(C, px, py, pz)` patch of `batch` at its location's
/// [`crop_box`], in order.
pub fn paste_batch<T: Copy>(
    out: &mut [T],
    out_shape: [usize; 4],
    batch: &[T],
    patch_shape: [usize; 4],
    locations: &[[usize; 6]],
    overlap: [usize; 3],
    padded: bool,
) -> Result<()> {
    let unit = patch_shape.iter().product::<usize>();
    let spatial = [out_shape[1], out_shape[2], out_shape[3]];
    let patch = [patch_shape[1], patch_shape[2], patch_shape[3]];
    for (n, loc) in locations.iter().enumerate() {
        let boxes = crop_box(*loc, overlap, spatial, padded, patch)?;
        paste(
            out,
            out_shape,
            &batch[n * unit..(n + 1) * unit],
            patch_shape,
            boxes,
        )?;
    }
    Ok(())
}

/// Average / Hann mode over a batch: [`accumulate`] each patch of `batch` at its location's
/// corner, in order.
pub fn accumulate_batch<T: Real>(
    out: &mut [T],
    mask: &mut [T],
    out_shape: [usize; 4],
    batch: &[T],
    patch_shape: [usize; 4],
    locations: &[[usize; 6]],
    weight: Option<&[T]>,
) -> Result<()> {
    let unit = patch_shape.iter().product::<usize>();
    for (n, loc) in locations.iter().enumerate() {
        let at = [loc[0], loc[1], loc[2]];
        let patch = &batch[n * unit..(n + 1) * unit];
        accumulate(out, mask, out_shape, patch, patch_shape, at, weight)?;
    }
    Ok(())
}

/// `out[:, box] += patch * weight` and `mask[:, box] += weight` (`weight` 1 when `None`, the
/// average mode), the box starting at `dst`. The product is rounded before the add, as torch does.
pub fn accumulate<T: Real>(
    out: &mut [T],
    mask: &mut [T],
    out_shape: [usize; 4],
    patch: &[T],
    patch_shape: [usize; 4],
    dst: [usize; 3],
    weight: Option<&[T]>,
) -> Result<()> {
    let [c_n, px, py, pz] = patch_shape;
    check_box(out_shape, dst, [px, py, pz])?;
    if c_n != out_shape[0] || weight.is_some_and(|w| w.len() != px * py * pz) {
        return Err(Error::Runtime(format!(
            "a {patch_shape:?} patch and its window do not match the {out_shape:?} output"
        )));
    }
    let one = T::from_f64(1.0);
    let [_, ox, oy, oz] = out_shape;
    for c in 0..c_n {
        for x in 0..px {
            for y in 0..py {
                let s = ((c * px + x) * py + y) * pz;
                let d = ((c * ox + dst[0] + x) * oy + dst[1] + y) * oz + dst[2];
                let w0 = (x * py + y) * pz;
                for z in 0..pz {
                    let w = weight.map_or(one, |w| w[w0 + z]);
                    let v = patch[s + z];
                    out[d + z] = out[d + z] + if weight.is_some() { v * w } else { v };
                    mask[d + z] = mask[d + z] + w;
                }
            }
        }
    }
    Ok(())
}
