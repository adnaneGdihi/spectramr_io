//! One separable gather: `dst[i0, .., ik] = src[m0[i0], .., mk[ik]]`, or `fill` where any map
//! entry is [`FILL`]. Crop, pad (every index mode), flip and crop-or-pad are this kernel with
//! different per-axis maps, so they share one tested copy loop.
//!
//! Trailing axes whose map is the identity over the whole source axis are merged into one
//! contiguous block (a `(C, W, H, 1)` volume copies `H` elements per row, not one). The innermost
//! non-identity map is compiled once per call into segments (copy, reversed copy, fill, single
//! element), so a row is a few `copy_from_slice` calls. A one-index innermost map (a depth-1 patch
//! of a `(C, H, W, D)` volume) folds into the row's offset instead, and the axis above it is the
//! row, read with a stride, so a row is not one element and one `memmove` call. Parallel over output rows with
//! `scoped_par::try_for_each_run` above [`scoped_par::PAR_MIN_BYTES`]; each element is written by exactly one
//! thread from the same source element, so the result is bitwise independent of the thread count.
//! Peak memory: the output plus `sum(out dims)` map entries; no per-thread scratch.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::super::core::shape::{advance, numel, unravel};

/// A map entry that writes the fill value.
pub const FILL: isize = -1;

#[derive(Clone, Copy, Debug)]
enum Seg {
    Copy {
        dst: usize,
        src: usize,
        len: usize,
    },
    Rev {
        dst: usize,
        src_last: usize,
        len: usize,
    },
    Fill {
        dst: usize,
        len: usize,
    },
}

/// Validates `maps` against the shapes; returns the output shape.
fn check(
    src_shape: &[usize],
    maps: &[Vec<isize>],
    src_len: usize,
    dst_len: usize,
) -> Result<Vec<usize>> {
    if maps.len() != src_shape.len() {
        return Err(Error::Value(format!(
            "{} axis maps for a {}-D array",
            maps.len(),
            src_shape.len()
        )));
    }
    let n_src = numel(src_shape, 1)?;
    if n_src != src_len {
        return Err(Error::Value(format!(
            "shape {src_shape:?} holds {n_src} elements, the input has {src_len}"
        )));
    }
    let out: Vec<usize> = maps.iter().map(Vec::len).collect();
    let n_out = numel(&out, 1)?;
    if n_out != dst_len {
        return Err(Error::Value(format!(
            "output shape {out:?} holds {n_out} elements, the output has {dst_len}"
        )));
    }
    for (ax, (m, &n)) in maps.iter().zip(src_shape).enumerate() {
        if let Some(&bad) = m.iter().find(|&&i| i != FILL && (i < 0 || i as usize >= n)) {
            return Err(Error::Index(format!(
                "axis {ax}: index {bad} outside 0..{n}"
            )));
        }
    }
    Ok(out)
}

fn is_identity(m: &[isize], n: usize) -> bool {
    m.len() == n && m.iter().enumerate().all(|(i, &v)| v == i as isize)
}

/// Segments of one row: the map `m` over `block`-element units.
fn segments(m: &[isize], block: usize) -> Vec<Seg> {
    let mut segs: Vec<Seg> = Vec::new();
    let mut i = 0;
    while i < m.len() {
        let start = i;
        let v = m[i];
        i += 1;
        if v == FILL {
            while i < m.len() && m[i] == FILL {
                i += 1;
            }
            segs.push(Seg::Fill {
                dst: start * block,
                len: (i - start) * block,
            });
        } else if i < m.len() && m[i] == v + 1 {
            while i < m.len() && m[i] == m[i - 1] + 1 {
                i += 1;
            }
            let len = (i - start) * block;
            segs.push(Seg::Copy {
                dst: start * block,
                src: v as usize * block,
                len,
            });
        } else if block == 1 && i < m.len() && m[i] == v - 1 && m[i] >= 0 {
            while i < m.len() && m[i] == m[i - 1] - 1 && m[i] >= 0 {
                i += 1;
            }
            segs.push(Seg::Rev {
                dst: start,
                src_last: v as usize,
                len: i - start,
            });
        } else {
            segs.push(Seg::Copy {
                dst: start * block,
                src: v as usize * block,
                len: block,
            });
        }
    }
    segs
}

fn fill_row<T: Copy>(src_row: &[T], dst_row: &mut [T], segs: &[Seg], fill: T) {
    for s in segs {
        match *s {
            Seg::Copy { dst, src, len } => {
                dst_row[dst..dst + len].copy_from_slice(&src_row[src..src + len]);
            }
            Seg::Rev { dst, src_last, len } => {
                let from = &src_row[src_last + 1 - len..=src_last];
                for (o, v) in dst_row[dst..dst + len].iter_mut().zip(from.iter().rev()) {
                    *o = *v;
                }
            }
            Seg::Fill { dst, len } => dst_row[dst..dst + len].fill(fill),
        }
    }
}

/// The gather on exactly `threads` threads (1 runs inline).
pub fn gather_threads<T: Copy + Send + Sync>(
    src: &[T],
    src_shape: &[usize],
    maps: &[Vec<isize>],
    fill: T,
    dst: &mut [T],
    threads: usize,
) -> Result<()> {
    let out = check(src_shape, maps, src.len(), dst.len())?;
    if dst.is_empty() {
        return Ok(());
    }
    if src_shape.is_empty() {
        dst[0] = src[0];
        return Ok(());
    }
    // Merge trailing identity axes into a block; `k` is the innermost axis that is not merged.
    let mut k = src_shape.len();
    let mut block = 1usize;
    while k > 1 && is_identity(&maps[k - 1], src_shape[k - 1]) {
        k -= 1;
        block *= src_shape[k];
    }
    let k = k - 1;
    // A one-index innermost map (a depth-1 patch) would make every row one element.
    if block == 1 && k >= 1 && out[k] == 1 && maps[k][0] != FILL {
        return strided(src, src_shape, maps, fill, dst, k, threads);
    }
    let segs = segments(&maps[k], block);
    let row_out = out[k] * block;
    let row_src = src_shape[k] * block;
    let lead = &maps[..k];
    let lead_src = &src_shape[..k];
    let mut src_strides = vec![row_src; k];
    for a in (0..k.saturating_sub(1)).rev() {
        src_strides[a] = src_strides[a + 1] * lead_src[a + 1];
    }
    let rows = |first: usize, run: &mut [T]| -> Result<()> {
        let mut idx = unravel(first, &out[..k]);
        for dst_row in run.chunks_exact_mut(row_out) {
            let mut off = Some(0usize);
            for (a, &i) in idx.iter().enumerate() {
                let v = lead[a][i];
                off = if v == FILL {
                    None
                } else {
                    off.map(|o| o + v as usize * src_strides[a])
                };
            }
            match off {
                Some(o) => fill_row(&src[o..o + row_src], dst_row, &segs, fill),
                None => dst_row.fill(fill),
            }
            advance(&mut idx, &out[..k]);
        }
        Ok(())
    };
    let t = scoped_par::threads_for(std::mem::size_of_val(dst), threads);
    scoped_par::try_for_each_run(dst, row_out, t, rows)
}

/// [`gather_threads`] when axis `k` (the innermost not merged, with only singleton axes after it)
/// reads one source index `c`: `c` folds into the row's offset and the rows run over axis `k - 1`,
/// one strided element at a time, `src[off + c + m[j] * n_k]`.
fn strided<T: Copy + Send + Sync>(
    src: &[T],
    shape: &[usize],
    maps: &[Vec<isize>],
    fill: T,
    dst: &mut [T],
    k: usize,
    threads: usize,
) -> Result<()> {
    let j = k - 1;
    let c = maps[k][0] as usize;
    let out: Vec<usize> = maps.iter().map(Vec::len).collect();
    let mut strides = vec![shape[k]; k];
    for a in (0..j).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    let (inner, step, row) = (&maps[j], strides[j], out[j]);
    let lead = &maps[..j];
    let rows = |first: usize, run: &mut [T]| -> Result<()> {
        let mut idx = unravel(first, &out[..j]);
        for dst_row in run.chunks_exact_mut(row) {
            let mut off = Some(c);
            for (a, &i) in idx.iter().enumerate() {
                let v = lead[a][i];
                off = if v == FILL {
                    None
                } else {
                    off.map(|o| o + v as usize * strides[a])
                };
            }
            match off {
                Some(o) => {
                    for (d, &v) in dst_row.iter_mut().zip(inner) {
                        *d = if v == FILL {
                            fill
                        } else {
                            src[o + v as usize * step]
                        };
                    }
                }
                None => dst_row.fill(fill),
            }
            advance(&mut idx, &out[..j]);
        }
        Ok(())
    };
    let t = scoped_par::threads_for(std::mem::size_of_val(dst), threads);
    scoped_par::try_for_each_run(dst, row, t, rows)
}

/// Identity maps of `shape`.
pub fn identity_maps(shape: &[usize]) -> Vec<Vec<isize>> {
    shape.iter().map(|&n| (0..n as isize).collect()).collect()
}

fn gather_typed<const N: usize>(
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
        1 => gather_typed::<1>(src, shape, maps, fill, dst, threads),
        2 => gather_typed::<2>(src, shape, maps, fill, dst, threads),
        4 => gather_typed::<4>(src, shape, maps, fill, dst, threads),
        8 => gather_typed::<8>(src, shape, maps, fill, dst, threads),
        16 => gather_typed::<16>(src, shape, maps, fill, dst, threads),
        n => Err(Error::Unsupported(format!(
            "elements of {n} bytes; the plane moves 1, 2, 4, 8 or 16-byte elements"
        ))),
    }
}
