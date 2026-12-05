//! Crop, pad and flip of a `(C, X, Y, Z)` volume of any element size (1, 2, 4, 8 or 16 bytes).
//!
//! Data movement only, so it is dtype-blind: the elements are moved as `[u8; N]` through the one
//! separable gather of `kernels::math::gather`, which makes every result bitwise and covers the
//! torch dtypes the plane's `Array` does not hold (int64, int8, bool, bfloat16). The fill value of
//! a constant pad arrives as the element's bytes, computed by the caller for the dtype.
//! Semantics are `data/volumes/{crop_pad,patching,flip}.py`: crop keeps `ini .. fin` per spatial
//! axis, pad takes `(i_ini, i_fin, j_ini, j_fin, k_ini, k_fin)`, flip reverses spatial axes.
//! Peak memory: the output plus `sum(out dims)` map entries.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::gather::gather_threads;
use super::super::kernels::math::pad::{PadMode, crop_maps, flip_maps, pad_maps};

/// The element sizes the gather is compiled for.
pub const ITEMSIZES: [usize; 5] = [1, 2, 4, 8, 16];

fn spatial_only(shape: &[usize]) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(shape)
        .map_err(|_| Error::Value(format!("a volume is (C, X, Y, Z), got shape {shape:?}")))
}

/// Maps keeping `ini[a] .. fin[a]` of spatial axis `a` (all channels).
pub fn crop(shape: &[usize], ini: [usize; 3], fin: [usize; 3]) -> Result<Vec<Vec<isize>>> {
    let s = spatial_only(shape)?;
    let mut start = vec![0usize];
    let mut size = vec![s[0]];
    for a in 0..3 {
        if fin[a] < ini[a] {
            return Err(Error::Index(format!(
                "axis {a}: crop end {} is before its start {}",
                fin[a], ini[a]
            )));
        }
        start.push(ini[a]);
        size.push(fin[a] - ini[a]);
    }
    crop_maps(&s, &start, &size)
}

/// Maps padding the spatial axes by `(ini, fin)` pairs with `mode`.
pub fn pad(shape: &[usize], bounds: [usize; 6], mode: PadMode) -> Result<Vec<Vec<isize>>> {
    let s = spatial_only(shape)?;
    let widths = [
        (0, 0),
        (bounds[0], bounds[1]),
        (bounds[2], bounds[3]),
        (bounds[4], bounds[5]),
    ];
    pad_maps(&s, &widths, mode)
}

/// Maps reversing the spatial axes in `axes` (0, 1, 2).
pub fn flip(shape: &[usize], axes: &[usize]) -> Result<Vec<Vec<isize>>> {
    let s = spatial_only(shape)?;
    if let Some(bad) = axes.iter().find(|&&a| a > 2) {
        return Err(Error::Value(format!("flip axis {bad} is not 0, 1 or 2")));
    }
    let shifted: Vec<usize> = axes.iter().map(|a| a + 1).collect();
    flip_maps(&s, &shifted)
}

/// The output shape of `maps`.
pub fn out_shape(maps: &[Vec<isize>]) -> Vec<usize> {
    maps.iter().map(Vec::len).collect()
}

fn typed<const N: usize>(
    src: &[u8],
    shape: &[usize],
    maps: &[Vec<isize>],
    fill: &[u8],
    dst: &mut [u8],
    threads: usize,
) -> Result<()> {
    let (s, sr) = src.as_chunks::<N>();
    let (d, dr) = dst.as_chunks_mut::<N>();
    let f: [u8; N] = fill
        .try_into()
        .map_err(|_| Error::Value(format!("fill has {} bytes, elements {N}", fill.len())))?;
    if !sr.is_empty() || !dr.is_empty() {
        return Err(Error::Value(format!(
            "buffer is not a whole number of {N}-byte elements"
        )));
    }
    gather_threads(s, shape, maps, f, d, threads)
}

/// `dst = gather(src)` over `itemsize`-byte elements.
pub fn gather_bytes(
    src: &[u8],
    itemsize: usize,
    shape: &[usize],
    maps: &[Vec<isize>],
    fill: &[u8],
    dst: &mut [u8],
    threads: usize,
) -> Result<()> {
    match itemsize {
        1 => typed::<1>(src, shape, maps, fill, dst, threads),
        2 => typed::<2>(src, shape, maps, fill, dst, threads),
        4 => typed::<4>(src, shape, maps, fill, dst, threads),
        8 => typed::<8>(src, shape, maps, fill, dst, threads),
        16 => typed::<16>(src, shape, maps, fill, dst, threads),
        n => Err(Error::Unsupported(format!(
            "elements of {n} bytes; the plane moves 1, 2, 4, 8 or 16-byte elements"
        ))),
    }
}
