//! The k-space multiplier's SIMD rows: [`fast_row`] for [`kspace::scale_rows`] and the fused
//! `out = x m` of [`scale_from`]. A row runs through `cscale` only when the row and its factors
//! are finite; any other row keeps `scale_rows`' scalar loop, so NaN signs never move.

use super::super::core::error::Result;
use super::super::core::scoped_par;
use super::super::kernels::math::cscale;
use super::C32;
use super::kspace::{Mul, Per, per_sample, scale_rows};

/// [`scale_rows`]' row through `cscale`'s SIMD loops when the row and its factors are finite;
/// `false` leaves a non-finite row to the scalar loop (its NaN signs). `col` is the column table's
/// offset for [`Per::Column`].
pub(super) fn fast_row(row: &mut [C32], m: Mul, per: Per, line: usize, col: usize) -> bool {
    let w = row.len();
    if !cscale::finite_c(row) {
        return false;
    }
    let at = match per {
        Per::Line => line,
        Per::Point => line * w,
        Per::Column => col,
    };
    match (m, per) {
        (Mul::Real(f), Per::Line) if f[at].is_finite() => cscale::real_const(row, f[at]),
        (Mul::Real(f), _) if cscale::finite(&f[at..at + w]) => {
            cscale::real_row(row, &f[at..at + w])
        }
        (Mul::Complex(f), Per::Line) if cscale::finite_c(&f[at..=at]) => {
            cscale::complex_const(row, f[at])
        }
        (Mul::Complex(f), _) if cscale::finite_c(&f[at..at + w]) => {
            cscale::complex_row(row, &f[at..at + w])
        }
        _ => return false,
    }
    true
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
            match real {
                Some(f) if cscale::finite_c(src) && cscale::finite(f) => {
                    cscale::real_row_from(src, row, f)
                }
                _ => {
                    row.copy_from_slice(src);
                    scale_rows(row, r, shape, m, per, ps);
                }
            }
        }
        Ok(())
    })
}
