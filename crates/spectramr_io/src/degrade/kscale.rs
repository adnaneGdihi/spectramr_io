//! The k-space multiplier's SIMD rows: [`scale_row`] for [`kspace::scale_rows`] and the fused
//! `out = x m` of [`scale_from`]. Finite operands go through `cscale`'s SIMD loops; anything else
//! keeps the scalar product per element, so NaN signs never move.

use super::super::core::error::Result;
use super::super::core::scoped_par;
use super::super::kernels::math::cscale;
use super::C32;
use super::kspace::{Mul, Per, per_sample, scale_rows};

/// Elements per finiteness test: a block is tested, then multiplied while it is still in L1, so
/// the row is read from memory once.
const BLOCK: usize = 128;

/// [`scale_rows`]' row, block by block: a block whose elements and factors are finite goes through
/// `cscale`'s SIMD loops (the scalar products' bits), any other block through the scalar product
/// per element, so NaN signs never move. `col` is the column table's offset for [`Per::Column`].
pub(super) fn scale_row(row: &mut [C32], m: Mul, per: Per, line: usize, col: usize) {
    let w = row.len();
    let at = match per {
        Per::Line => line,
        Per::Point => line * w,
        Per::Column => col,
    };
    for (k, blk) in row.chunks_mut(BLOCK).enumerate() {
        let o = k * BLOCK;
        let n = blk.len();
        let fast = cscale::finite_c(blk)
            && match (m, per) {
                (Mul::Real(f), Per::Line) => f[at].is_finite(),
                (Mul::Real(f), _) => cscale::finite(&f[at + o..at + o + n]),
                (Mul::Complex(f), Per::Line) => cscale::finite_c(&f[at..=at]),
                (Mul::Complex(f), _) => cscale::finite_c(&f[at + o..at + o + n]),
            };
        match (fast, m, per) {
            (true, Mul::Real(f), Per::Line) => cscale::real_const(blk, f[at]),
            (true, Mul::Real(f), _) => cscale::real_row(blk, &f[at + o..at + o + n]),
            (true, Mul::Complex(f), Per::Line) => cscale::complex_const(blk, f[at]),
            (true, Mul::Complex(f), _) => cscale::complex_row(blk, &f[at + o..at + o + n]),
            (false, _, Per::Line) => blk.iter_mut().for_each(|z| *z = m.apply(*z, at)),
            (false, ..) => {
                for (x, z) in blk.iter_mut().enumerate() {
                    *z = m.apply(*z, at + o + x);
                }
            }
        }
    }
}

/// `out = x * m` as [`kspace::scale`] computes `k *= m` on a copy of `x`, in one pass per finite
/// row; a non-finite row is copied and given to `scale_rows`.
pub(super) fn scale_from(
    x: &[C32],
    out: &mut [C32],
    shape: [usize; 4],
    m: Mul,
    per: Per,
    threads: usize,
) -> Result<()> {
    let ps = per_sample(shape, m, per, out.len())?;
    let [_, c, h, w] = shape;
    if w == 0 || out.is_empty() || x.len() != out.len() {
        out.copy_from_slice(x);
        return Ok(());
    }
    let t = scoped_par::threads_for(2 * std::mem::size_of_val(out), threads);
    scoped_par::try_for_each_run(out, w, t, |first, run| -> Result<()> {
        for (j, row) in run.chunks_exact_mut(w).enumerate() {
            let r = first + j;
            let src = &x[r * w..(r + 1) * w];
            let line = if ps { r / (c * h) * h } else { 0 } + r % h;
            let col = if ps { r / (c * h) * w } else { 0 };
            let real = match (m, per) {
                (Mul::Real(f), Per::Column) => Some(&f[col..col + w]),
                (Mul::Real(f), Per::Point) => Some(&f[line * w..(line + 1) * w]),
                _ => None,
            };
            if !real.is_some_and(|f| cscale::real_row_from_finite(src, row, f)) {
                row.copy_from_slice(src);
                scale_rows(row, r, shape, m, per, ps);
            }
        }
        Ok(())
    })
}
