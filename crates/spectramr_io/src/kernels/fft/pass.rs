//! One axis pass over one unit: roll the axis by `pre`, FFT along it, roll by `post`, scale.
//! The rolls are index arithmetic in the copies the pass makes anyway, so they are exact
//! permutations: the same values `numpy.fft.ifftshift` / `fftshift` would move.
//!
//! - Last axis (`inner == 1`): rows are contiguous; roll in place (or in the copy from `src`), one
//!   rustfft call over all rows of the unit, roll and scale in place.
//! - Any other axis: `tw` columns at a time are gathered into a contiguous tile (rolled on the
//!   way in), transformed as `tw` rows, and scattered back (rolled and scaled on the way out).
//!   A tile is `tw * n` elements, sized to stay in L1 (`tile_width`).

use super::plan::FftReal;
use super::transpose;
use num_complex::Complex;
use rustfft::Fft;
use std::sync::Arc;

/// One transformed axis inside a unit: `outer` slabs of `n x inner` elements.
pub(super) struct Axis<T: FftReal> {
    pub n: usize,
    pub outer: usize,
    pub inner: usize,
    pub pre: usize,
    pub post: usize,
    pub fft: Arc<dyn Fft<T>>,
}

/// Columns per tile: about 32 KiB of tile, one L1 cache, between 8 and 64 columns. A larger tile
/// evicts its own columns while the strided side is copied; the width never changes a bit.
pub(super) fn tile_width<T>(n: usize, inner: usize) -> usize {
    let per_col = n.max(1) * size_of::<Complex<T>>();
    ((32 << 10) / per_col).clamp(8, 64).min(inner.max(1))
}

/// `dst` = `src` rolled by `s` (`dst[(i + s) % n] = src[i]`); `s < n`.
#[inline]
fn roll_copy<T: Copy>(src: &[T], dst: &mut [T], s: usize) {
    let n = src.len();
    dst[s..].copy_from_slice(&src[..n - s]);
    dst[..s].copy_from_slice(&src[n - s..]);
}

/// Every pass of one unit, in `axes` order. The first reads `src` when given; the last scales.
pub(super) fn unit<T: FftReal>(
    axes: &[Axis<T>],
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    scale: Option<T>,
    tile: &mut [Complex<T>],
    fft_scratch: &mut [Complex<T>],
) {
    let last = axes.len().saturating_sub(1);
    for (k, ax) in axes.iter().enumerate() {
        let from = if k == 0 { src } else { None };
        let s = if k == last { scale } else { None };
        let fs = &mut fft_scratch[..ax.fft.get_inplace_scratch_len()];
        if ax.inner == 1 {
            rows(ax, from, buf, s, fs);
        } else {
            tiles(ax, from, buf, s, tile, fs);
        }
    }
}

/// Rows per block of the contiguous pass: about 64 KiB, so a block's shift, transform and scale
/// run in L2 instead of three passes over the whole unit.
fn row_block<T>(n: usize) -> usize {
    ((64 << 10) / (n.max(1) * size_of::<Complex<T>>())).max(1)
}

pub(super) fn rows<T: FftReal>(
    ax: &Axis<T>,
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    scale: Option<T>,
    fs: &mut [Complex<T>],
) {
    let n = ax.n;
    let block = row_block::<T>(n) * n;
    for (b, d) in buf.chunks_mut(block).enumerate() {
        match src {
            Some(s) => {
                let s = &s[b * block..b * block + d.len()];
                for (d, r) in d.chunks_exact_mut(n).zip(s.chunks_exact(n)) {
                    roll_copy(r, d, ax.pre);
                }
            }
            None if ax.pre != 0 => d.chunks_exact_mut(n).for_each(|d| d.rotate_right(ax.pre)),
            None => {}
        }
        ax.fft.process_with_scratch(d, fs);
        for d in d.chunks_exact_mut(n) {
            if ax.post != 0 {
                d.rotate_right(ax.post);
            }
            if let Some(c) = scale {
                d.iter_mut().for_each(|v| *v = *v * c);
            }
        }
    }
}

pub(super) fn tiles<T: FftReal>(
    ax: &Axis<T>,
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    scale: Option<T>,
    tile: &mut [Complex<T>],
    fs: &mut [Complex<T>],
) {
    let (n, inner) = (ax.n, ax.inner);
    let slab = n * inner;
    let tw = tile_width::<T>(n, inner);
    if let Some((src, buf, tile)) = as_c32(src, buf, tile)
        && transpose::available()
    {
        let scale = scale.map(|c| c.to_f64() as f32);
        for o in 0..ax.outer {
            let base = o * slab;
            for c0 in (0..inner).step_by(tw) {
                let w = tw.min(inner - c0);
                let t = &mut tile[..w * n];
                let from = src.map_or(&buf[base..base + slab], |s| &s[base..base + slab]);
                transpose::gather(from, t, (n, inner, c0, w, ax.pre));
                // SAFETY: `fft` is the plan of this `T`, which is f32 here.
                let fft: &Arc<dyn Fft<f32>> = unsafe { &*(&raw const ax.fft).cast() };
                let fs: &mut [Complex<f32>] =
                    unsafe { std::slice::from_raw_parts_mut(fs.as_mut_ptr().cast(), fs.len()) };
                fft.process_with_scratch(t, fs);
                transpose::scatter(
                    t,
                    &mut buf[base..base + slab],
                    (n, inner, c0, w, ax.post),
                    scale,
                );
            }
        }
        return;
    }
    for o in 0..ax.outer {
        let base = o * slab;
        let mut c0 = 0;
        while c0 < inner {
            let w = tw.min(inner - c0);
            let t = &mut tile[..w * n];
            {
                let from = match src {
                    Some(s) => &s[base..base + slab],
                    None => &buf[base..base + slab],
                };
                let mut dr = ax.pre;
                for r in 0..n {
                    let row = &from[r * inner + c0..r * inner + c0 + w];
                    for (k, v) in row.iter().enumerate() {
                        t[k * n + dr] = *v;
                    }
                    dr = if dr + 1 == n { 0 } else { dr + 1 };
                }
            }
            ax.fft.process_with_scratch(t, fs);
            let to = &mut buf[base..base + slab];
            let mut dr = ax.post;
            for r in 0..n {
                let row = &mut to[dr * inner + c0..dr * inner + c0 + w];
                match scale {
                    Some(c) => row
                        .iter_mut()
                        .enumerate()
                        .for_each(|(k, v)| *v = t[k * n + r] * c),
                    None => row
                        .iter_mut()
                        .enumerate()
                        .for_each(|(k, v)| *v = t[k * n + r]),
                }
                dr = if dr + 1 == n { 0 } else { dr + 1 };
            }
            c0 += w;
        }
    }
}

type Views<'a> = (
    Option<&'a [Complex<f32>]>,
    &'a mut [Complex<f32>],
    &'a mut [Complex<f32>],
);

/// The complex64 views of a pass's buffers when `T` is f32, for `transpose`'s blocks.
fn as_c32<'a, T: FftReal>(
    src: Option<&'a [Complex<T>]>,
    buf: &'a mut [Complex<T>],
    tile: &'a mut [Complex<T>],
) -> Option<Views<'a>> {
    if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f32>() {
        return None;
    }
    // SAFETY: T is f32, so each slice is reinterpreted as itself.
    unsafe {
        Some((
            src.map(|s| std::slice::from_raw_parts(s.as_ptr().cast(), s.len())),
            std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(), buf.len()),
            std::slice::from_raw_parts_mut(tile.as_mut_ptr().cast(), tile.len()),
        ))
    }
}
