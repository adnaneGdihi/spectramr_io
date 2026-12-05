//! Cartesian phase-encode undersampling (family ii): D3 `cartesian_undersamp`
//! (`slice2d/sampling_cartesian.py`), a 0/1 line mask through [`kspace::scale_lines`].
//!
//! `R = 1 + (R_max - 1) θ`; `R <= 1` returns the complexified `x` as the owner does (`|x|` for a
//! real input). The centre keeps
//! `n_center = min(max(1, int(H cf)), max(1, round(H / R)))` lines from `H // 2 - n_center // 2`;
//! `n_outer = max(0, max(n_center, round(H / R)) - n_center)` more come from the other lines in
//! permutation order (`outer_line_count`). Python's `int` truncates, its `round` is half-even.
//!
//! Draws: one permutation of the outer pool per call, shared by every sample, as the owner's one
//! `randperm`: the `perm` draw (the owner's indices), or natively `rng::Stream`'s permutation at
//! counter 0. The seed does not depend on θ and the pool does not while `n_center` holds, so the
//! outer lines at a higher θ are a prefix of those at a lower one (nested). Equivalence given the
//! owner's permutation: the mask is exact, the FFT pair `FFT_RTOL`. Peak memory: in place, plus
//! one value per line and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::masks::rules::py_round;
use super::kspace::Mul;
use super::lines::{finite, through_kspace};
use super::{Applied, C32, Ctx};

/// The outer-line permutation: the owner's `perm` draw, or the stream's.
fn permutation(ctx: &Ctx, n: usize) -> Result<Vec<usize>> {
    let perm: Vec<usize> = match ctx.draws.take("perm") {
        Some(p) => p.iter().map(|&v| v as usize).collect(),
        None => {
            let mut p = vec![0u64; n];
            ctx.stream.permutation_into(0, &mut p)?;
            p.iter().map(|&v| v as usize).collect()
        }
    };
    let mut seen = vec![false; n];
    if perm.len() != n
        || perm
            .iter()
            .any(|&i| i >= n || std::mem::replace(&mut seen[i], true))
    {
        return Err(Error::Value(format!(
            "draw \"perm\" must be a permutation of {n} lines"
        )));
    }
    Ok(perm)
}

pub(super) fn cartesian(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (r_max, cf) = (ctx.opt("R_max", 8.0)?, ctx.opt("center_fraction", 0.08)?);
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    if r <= 1.0 {
        return Ok(Applied::Done);
    }
    let h = ctx.shape[2];
    let hf = h as f64;
    let n_center = (finite(hf * cf)? as i64)
        .max(1)
        .min(py_round(finite(hf / r)?).max(1));
    let cs = (h as i64 / 2 - n_center / 2) as usize;
    let ce = cs + n_center as usize;
    let n_outer = (n_center.max(py_round(finite(hf / r.max(1e-6))?)) - n_center).max(0) as usize;
    let pool: Vec<usize> = (0..cs).chain(ce..h).collect();
    let perm = permutation(ctx, pool.len())?;
    let mut mask = vec![0f32; h];
    mask[cs..ce].fill(1.0);
    for &j in perm.iter().take(n_outer) {
        mask[pool[j]] = 1.0;
    }
    through_kspace(ctx, buf, Mul::Real(&mask))
}
