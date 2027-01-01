//! `as_closest_canonical` as data movement on a tensor: the last three axes of a `(lead, X, Y, Z)`
//! volume flipped and transposed into a fresh contiguous buffer. The orientation comes from the
//! host affine (`orientation::canonical`); the gather described here is what both the CPU path
//! (below) and the CUDA launcher (`backend::cuda::reorient`) execute, so they cannot disagree.
//!
//! Pure byte movement by element width (1, 2, 4, 8 or 16 bytes: every integer, float and complex
//! dtype), so the result is bitwise whatever the dtype and NaN payloads survive.

use super::error::{Error, Result};
use super::geometry::Affine;
use super::orientation;
use super::scoped_par;

/// Name of the op in the CPU/CUDA coverage tables.
pub const OP: &str = "reorient";

/// `out[b, i, j, k] = src[b * vol + base + i * stride[0] + j * stride[1] + k * stride[2]]`, in
/// elements; a flipped axis has a negative stride and `base` starts it at its last index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gather {
    pub lead: usize,
    pub dims: [usize; 3],
    pub strides: [isize; 3],
    pub base: isize,
    pub vol: usize,
}

impl Gather {
    /// The gather of `flip` (per input axis) then `transpose(perm)` of the spatial `shape`.
    pub fn new(lead: usize, shape: [usize; 3], perm: [usize; 3], flips: [bool; 3]) -> Result<Self> {
        let mut seen = [false; 3];
        for &p in &perm {
            if p > 2 || std::mem::replace(&mut seen[p], true) {
                return Err(Error::Value(format!(
                    "perm {perm:?} is not a permutation of the three spatial axes"
                )));
            }
        }
        let too_big = || Error::Value(format!("a volume of {lead} x {shape:?} overflows"));
        let vol = shape
            .iter()
            .try_fold(1usize, |a, &n| a.checked_mul(n))
            .ok_or_else(too_big)?;
        lead.checked_mul(vol)
            .and_then(|n| isize::try_from(n).ok())
            .ok_or_else(too_big)?;
        let in_strides = [shape[1] * shape[2], shape[2], 1];
        let (mut dims, mut strides, mut base) = ([0; 3], [0isize; 3], 0isize);
        for d in 0..3 {
            let a = perm[d];
            dims[d] = shape[a];
            let s = in_strides[a] as isize;
            if flips[a] {
                strides[d] = -s;
                base += (shape[a] as isize - 1).max(0) * s;
            } else {
                strides[d] = s;
            }
        }
        Ok(Self {
            lead,
            dims,
            strides,
            base,
            vol,
        })
    }

    /// Elements of the volume batch (input and output alike).
    pub fn len(&self) -> usize {
        self.lead * self.vol
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The gather and the affine of `as_closest_canonical` for `aff` on a `(lead, shape)` volume; the
/// identity gather and `aff` itself when it is already RAS+.
pub fn plan(aff: &Affine, lead: usize, shape: [usize; 3]) -> Result<(Gather, Affine)> {
    match orientation::canonical(aff, shape)? {
        Some(c) => Ok((Gather::new(lead, shape, c.perm, c.flips)?, c.affine)),
        None => Ok((Gather::new(lead, shape, [0, 1, 2], [false; 3])?, *aff)),
    }
}

/// One output row: `n` elements of `src` from `start` in steps of `step`.
fn row<T: Copy>(src: &[T], start: isize, step: isize, out: &mut [T]) {
    let n = out.len() as isize;
    match step {
        1 => out.copy_from_slice(&src[start as usize..(start + n) as usize]),
        -1 => {
            let lo = (start - n + 1) as usize;
            for (o, v) in out.iter_mut().zip(src[lo..=start as usize].iter().rev()) {
                *o = *v;
            }
        }
        _ => {
            let mut at = start;
            for o in out.iter_mut() {
                *o = src[at as usize];
                at += step;
            }
        }
    }
}

/// Edge of the square blocks a transposing gather copies.
const TILE: usize = 64;

/// The planes `first..` of the output in `run`, for a gather whose rows stride through `src`.
/// A block pairs the row axis with the output axis that is contiguous in `src` and goes through a
/// small buffer: source rows lie a power of two apart and would evict each other from the cache.
fn tiled<T: Copy>(g: &Gather, src: &[T], first: usize, run: &mut [T]) {
    let [n0, n1, n2] = g.dims;
    let [s0, s1, s2] = g.strides;
    let plane = n1 * n2;
    // The contiguous axis is `j` (blocks inside one plane) or `i` (a group of planes).
    let by_i = s1.unsigned_abs() != 1;
    let (step, stride) = if by_i { (plane, s0) } else { (n2, s1) };
    let mut buf = [src[0]; TILE * TILE];
    let planes = run.len() / plane;
    let mut p = 0;
    while p < planes {
        let (b, i) = ((first + p) / n0, (first + p) % n0);
        let ni = if by_i {
            TILE.min(n0 - i).min(planes - p)
        } else {
            1
        };
        let block = &mut run[p * plane..(p + ni) * plane];
        let (along, rows) = if by_i { (ni, n1) } else { (n1, 1) };
        for j in 0..rows {
            for a0 in (0..along).step_by(TILE) {
                let na = TILE.min(along - a0);
                let (ia, ja) = if by_i { (i + a0, j) } else { (i, a0) };
                let at = (b * g.vol) as isize + g.base + ia as isize * s0 + ja as isize * s1;
                for k0 in (0..n2).step_by(TILE) {
                    let len = TILE.min(n2 - k0);
                    for (dk, out) in buf
                        .as_chunks_mut::<TILE>()
                        .0
                        .iter_mut()
                        .take(len)
                        .enumerate()
                    {
                        row(src, at + (k0 + dk) as isize * s2, stride, &mut out[..na]);
                    }
                    for da in 0..na {
                        let start = j * n2 + (a0 + da) * step + k0;
                        for (dk, o) in block[start..start + len].iter_mut().enumerate() {
                            *o = buf[dk * TILE + da];
                        }
                    }
                }
            }
        }
        p += ni;
    }
}

fn run<const N: usize>(g: &Gather, src: &[u8], dst: &mut [u8], threads: usize) {
    let (s, d) = (src.as_chunks::<N>().0, dst.as_chunks_mut::<N>().0);
    let [n0, n1, n2] = g.dims;
    let t = scoped_par::threads_for(std::mem::size_of_val(d), threads);
    let transposes = g.strides[2].unsigned_abs() != 1;
    let unit = if transposes { n1 * n2 } else { n2 };
    scoped_par::for_each_run(d, unit, t, |first, run| {
        if transposes {
            return tiled(g, s, first, run);
        }
        for (k, out) in run.chunks_exact_mut(n2).enumerate() {
            let r = first + k;
            let (b, rest) = (r / (n0 * n1), r % (n0 * n1));
            let (i, j) = (rest / n1, rest % n1);
            let start = (b * g.vol) as isize
                + g.base
                + i as isize * g.strides[0]
                + j as isize * g.strides[1];
            row(s, start, g.strides[2], out);
        }
    });
}

/// Run `g` over `src` into `dst` (both `g.len()` elements of `elem` bytes) on `threads` threads.
pub fn reorient_into(
    g: &Gather,
    elem: usize,
    src: &[u8],
    dst: &mut [u8],
    threads: usize,
) -> Result<()> {
    let want = g.len() * elem;
    if src.len() != want || dst.len() != want {
        return Err(Error::Value(format!(
            "reorient of {} elements of {elem} bytes needs {want} bytes in and out, got {} and {}",
            g.len(),
            src.len(),
            dst.len()
        )));
    }
    if g.is_empty() {
        return Ok(());
    }
    match elem {
        1 => run::<1>(g, src, dst, threads),
        2 => run::<2>(g, src, dst, threads),
        4 => run::<4>(g, src, dst, threads),
        8 => run::<8>(g, src, dst, threads),
        16 => run::<16>(g, src, dst, threads),
        _ => {
            return Err(Error::Value(format!(
                "elem must be 1, 2, 4, 8 or 16 bytes, got {elem}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "reorient_tests.rs"]
mod tests;
