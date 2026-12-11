//! One axis pass over one unit: roll the axis by `pre`, FFT along it, roll by `post`, scale.
//! The rolls are index arithmetic in the copies the pass makes anyway, so they are exact
//! permutations: the same values `numpy.fft.ifftshift` / `fftshift` would move.
//!
//! - Last axis (`inner == 1`): rows are contiguous; roll in place (or in the copy from `src`), one
//!   rustfft call over all rows of the unit, roll and scale in place.
//! - Any other axis: `tw` columns at a time are gathered into a contiguous tile (rolled on the
//!   way in), transformed as `tw` rows, and scattered back (rolled and scaled on the way out).
//!   A tile is `tw * n` elements, sized to stay in L2 (`tile_width`).

use super::plan::FftReal;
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

/// Rows moved together by the tile gather and scatter, so each tile column is written (and read)
/// in runs of `RB` adjacent elements instead of one element per cache line.
const RB: usize = 4;

/// Columns per tile: about 128 KiB of tile, between 4 and 64 columns.
pub(super) fn tile_width<T>(n: usize, inner: usize) -> usize {
    let per_col = n.max(1) * size_of::<Complex<T>>();
    ((128 << 10) / per_col).clamp(4, 64).min(inner.max(1))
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

fn rows<T: FftReal>(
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

fn tiles<T: FftReal>(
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
                let mut r = 0;
                while r < n {
                    let dr = (ax.pre + r) % n;
                    if r + RB <= n && dr + RB <= n {
                        // RB source rows land in RB adjacent tile slots per column.
                        let rows: [&[Complex<T>]; RB] =
                            std::array::from_fn(|j| &from[(r + j) * inner + c0..][..w]);
                        for k in 0..w {
                            let d = &mut t[k * n + dr..k * n + dr + RB];
                            for j in 0..RB {
                                d[j] = rows[j][k];
                            }
                        }
                        r += RB;
                    } else {
                        let row = &from[r * inner + c0..r * inner + c0 + w];
                        for (k, v) in row.iter().enumerate() {
                            t[k * n + dr] = *v;
                        }
                        r += 1;
                    }
                }
            }
            ax.fft.process_with_scratch(t, fs);
            let to = &mut buf[base..base + slab];
            let mut r = 0;
            while r < n {
                let dr = (ax.post + r) % n;
                if r + RB <= n && dr + RB <= n {
                    // RB adjacent tile slots per column go to RB destination rows.
                    let (_, rest) = to.split_at_mut(dr * inner);
                    let rows: [&mut [Complex<T>]; RB] = {
                        let mut it = rest.chunks_mut(inner);
                        std::array::from_fn(|_| &mut it.next().expect("row in slab")[c0..c0 + w])
                    };
                    for k in 0..w {
                        let s = &t[k * n + r..k * n + r + RB];
                        for j in 0..RB {
                            rows[j][k] = match scale {
                                Some(c) => s[j] * c,
                                None => s[j],
                            };
                        }
                    }
                    r += RB;
                } else {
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
                    r += 1;
                }
            }
            c0 += w;
        }
    }
}
