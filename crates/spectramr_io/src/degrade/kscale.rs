//! The fused `out = x m` of [`scale_from`] for the k-space multiplier: a finite row goes through
//! `cscale`'s SIMD product in one pass; anything else is copied and keeps `scale_rows`' scalar
//! loop, so NaN signs never move. In-place `scale_rows` stays scalar: a separate SIMD fast path
//! measured slower there (d77dc5a: b0 t=1 23.4 -> 25.3 ms, concomitant_phase 4.74 -> 5.76 ms).

use super::super::core::error::Result;
use super::super::core::scoped_par;
use super::super::kernels::math::cscale;
use super::C32;
use super::kspace::{Mul, Per, per_sample, scale_rows};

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
