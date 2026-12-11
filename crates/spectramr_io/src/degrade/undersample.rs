//! Cartesian phase-encode undersampling (family ii), each a 0/1 line mask (a centre band plus
//! outer lines in a drawn order) through [`kspace::scale`]:
//!
//! - D3 `cartesian_undersamp` (`slice2d/sampling_cartesian.py`): `R = 1 + (R_max - 1) θ`; the
//!   centre keeps `n_center = min(max(1, int(H cf)), max(1, round(H / R)))` lines from
//!   `H // 2 - n_center // 2`; `n_outer = max(0, max(n_center, round(H / R)) - n_center)` more
//!   come from the other lines in uniform permutation order (`outer_line_count`).
//! - D4b `vd_cartesian` (same file): the same band and count, the outer lines drawn without
//!   replacement with `p ∝ (1 + |2 f|)^-α` (torch's `multinomial`). Its rule is not
//!   `masks::vd_cartesian_1d`'s (that band is `round(n cf)` lines from `(n - k) // 2` and the cut
//!   `round(n e)`), so only the weighted order is shared: `Stream::sample_weighted_into`.
//! - D4 `vd_undersamp` (`slice2d/sampling_vd_radial.py::degrade_variable_density_2d`): a 2-D
//!   Bernoulli mask, `keep = u < min(c p, 1)` with `p = (1 + r)^-α / max` on the `2 f` grid and `c`
//!   the owner's 40-step float32 bisection (`_calibrate_bernoulli_scale`) for a mean of
//!   `max(0, (H W / R - n_dc) / (H W))`, plus the 5 x 5 block at the centre (`n_dc` its size).
//!   Draw `rand`, `H W` uniforms per call (one mask for the batch); natively the stream's, so a
//!   point kept at θ is kept at every lower θ (nested: `c p` falls with θ). The bisection's mean
//!   sums in float64 where torch's float32 cascade may differ in the last bit, which can move
//!   `c` by one bisection step only when a mean lands within an ulp of the target.
//! - core `kspace_undersample` (`core/metrics/meta_evaluation/simulator.py`): keep
//!   `max(1, round(max(0.05, 1 - θ) H))` lines, the band `[(H - c) // 2, (H + c) // 2)`,
//!   `c = max(1, round(0.08 H))`, then the rest in uniform permutation order. θ is not clamped and
//!   the owner always rounds through the FFT pair, also at a full mask.
//!
//! `R <= 1` returns the complexified `x` (`|x|` for a real input), as the owners do. Python's `int`
//! truncates, its `round` is half-even.
//!
//! Draws: one order of the outer pool per call, shared by every sample: `perm` (the owner's
//! `randperm`, positions in the pool) or `lines` (D4b: the owner's `multinomial` line indices);
//! natively the stream's permutation or weighted order at counter 0. The seed does not depend on θ
//! and the pool does not while the band holds, so the outer lines at a higher θ are a prefix of
//! those at a lower one (nested). Equivalence given the owner's draws: the mask is exact, the FFT
//! pair `FFT_RTOL`. Peak memory: in place, plus one value per line and the FFT's per-thread tiles.

use std::ops::Range;

use super::super::core::error::{Error, Result};
use super::super::kernels::select::peak_abs;
use super::super::masks::rules::{py_round, py_slice};
use super::draws::Kind;
use super::grid::unit_axis;
use super::kplan::{self, Domain, Factors, KPlan};
use super::kspace::{Per, grid};
use super::lines::finite;
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex Cartesian = "cartesian_undersamp" by cartesian { R_max = 8.0, center_fraction = 0.08 });
super::op::numbers!(Complex Vd2d = "vd_undersamp" by vd_2d { R_max = 8.0, alpha = 3.0 });
super::op::numbers!(Complex VdCartesian = "vd_cartesian" by vd_cartesian {
    R_max = 8.0,
    alpha = 3.0,
    center_fraction = 0.08,
});

/// The outer-line permutation: the owner's `perm` draw, or the stream's.
pub(super) fn permutation(ctx: &Ctx, n: usize) -> Result<Vec<usize>> {
    permutation_at(ctx, n, 0)
}

/// [`permutation`] from the stream's permutation `index`.
fn permutation_at(ctx: &Ctx, n: usize, index: u64) -> Result<Vec<usize>> {
    let perm: Vec<usize> = match ctx.draws.take("perm") {
        Some(p) => p.iter().map(|&v| v as usize).collect(),
        None => {
            let mut p = vec![0u64; n];
            ctx.stream()?.permutation_into(index, &mut p)?;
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

/// The lines outside `band`, ascending.
fn pool(h: usize, band: &Range<usize>) -> Vec<usize> {
    (0..band.start).chain(band.end..h).collect()
}

/// `band` plus `outer`, as a 0/1 line mask through k-space.
fn keep(ctx: &Ctx, band: Range<usize>, outer: &[usize]) -> KPlan<'static> {
    let mut mask = vec![0f32; ctx.shape[2]];
    mask[band].fill(1.0);
    for &l in outer {
        mask[l] = 1.0;
    }
    KPlan::Mul(Factors::Real(mask), Per::Line, Domain::Always)
}

super::kplan::host!(
    cartesian(Cartesian) = cartesian_plan,
    vd_cartesian(VdCartesian) = vd_cartesian_plan,
    core(CoreUndersample) = core_plan,
    vd_2d(Vd2d) = vd_2d_plan,
);

/// D3/D4b's `(R, band, n_outer)`, or `None` at `R <= 1`.
fn budget(ctx: &Ctx, r_max: f64, cf: f64) -> Result<Option<(Range<usize>, usize)>> {
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    if r <= 1.0 {
        return Ok(None);
    }
    band_budget(ctx.shape[2], r, cf).map(Some)
}

/// The centred band of `h` lines and the outer line count at acceleration `r` (> 1): the band
/// `max(1, int(h cf))` capped at `max(1, round(h / r))`, the outer lines `outer_line_count`. Also
/// `cartesian_mask_3d`'s ACS block and budget on a slice (D66).
pub(super) fn band_budget(h: usize, r: f64, cf: f64) -> Result<(Range<usize>, usize)> {
    let hf = h as f64;
    let n_center = (finite(hf * cf)? as i64)
        .max(1)
        .min(py_round(finite(hf / r)?).max(1));
    let cs = (h as i64 / 2 - n_center / 2) as usize;
    let n_outer = (n_center.max(py_round(finite(hf / r.max(1e-6))?)) - n_center).max(0) as usize;
    Ok((cs..cs + n_center as usize, n_outer))
}

pub(crate) fn cartesian_plan(o: &Cartesian, ctx: &Ctx) -> Result<KPlan<'static>> {
    let Some((band, n_outer)) = budget(ctx, o.R_max, o.center_fraction)? else {
        return Ok(KPlan::Skip(Applied::Done));
    };
    let pool = pool(ctx.shape[2], &band);
    let perm = permutation(ctx, pool.len())?;
    let outer: Vec<usize> = perm.iter().take(n_outer).map(|&j| pool[j]).collect();
    Ok(keep(ctx, band, &outer))
}

/// The digital twin's mask (`digital_twin/undersampling.py::simulate_undersampling`, rows) at
/// acceleration `r`: the band `int(h cf)` lines from `h // 2 - band // 2` (no floor or cap, unlike
/// D3), `outer_line_count` more in the order of permutation `index`.
pub(super) fn twin(ctx: &Ctx, buf: &mut [C32], r: f64, cf: f64, index: u64) -> Result<Applied> {
    let h = ctx.shape[2];
    let n_center = finite(h as f64 * cf)? as i64;
    let cs = (h as i64 / 2 - n_center / 2) as usize;
    let band = cs..cs + n_center as usize;
    let n_outer = (n_center.max(py_round(finite(h as f64 / r.max(1e-6))?)) - n_center).max(0);
    let pool = pool(h, &band);
    let perm = permutation_at(ctx, pool.len(), index)?;
    let outer: Vec<usize> = perm
        .iter()
        .take(n_outer as usize)
        .map(|&j| pool[j])
        .collect();
    kplan::run(ctx, buf, keep(ctx, band, &outer))
}

pub(crate) fn vd_cartesian_plan(o: &VdCartesian, ctx: &Ctx) -> Result<KPlan<'static>> {
    let alpha = o.alpha;
    let Some((band, n_outer)) = budget(ctx, o.R_max, o.center_fraction)? else {
        return Ok(KPlan::Skip(Applied::Done));
    };
    let outer = weighted_outer(ctx, ctx.shape[2], &band, n_outer, alpha)?;
    Ok(keep(ctx, band, &outer))
}

/// `n_outer` distinct lines of `h` outside `band`, drawn without replacement with weight
/// `(1 + |2 f|)^-alpha` (`f` the centred frequency): the draw `lines` when given (the owner's
/// `multinomial`), else the stream's weighted order (D4b, D66).
pub(super) fn weighted_outer(
    ctx: &Ctx,
    h: usize,
    band: &Range<usize>,
    n_outer: usize,
    alpha: f64,
) -> Result<Vec<usize>> {
    let pool = pool(h, band);
    Ok(match ctx.draws.take("lines") {
        Some(l) => {
            let l: Vec<usize> = l.iter().map(|&v| v as usize).collect();
            let mut seen = vec![false; h];
            if l.len() != n_outer
                || l.iter()
                    .any(|&i| i >= h || band.contains(&i) || std::mem::replace(&mut seen[i], true))
            {
                return Err(Error::Value(format!(
                    "draw \"lines\" must be {n_outer} distinct lines outside the centre band"
                )));
            }
            l
        }
        None => {
            let p: Vec<f64> = super::kspace::centred_freqs(h)
                .iter()
                .map(|f| f64::from((1.0 + (2.0 * f).abs()).powf(-alpha as f32)))
                .collect();
            let w: Vec<f64> = pool.iter().map(|&l| p[l]).collect();
            let mut order = vec![0u64; n_outer];
            ctx.stream()?.sample_weighted_into(0, &w, &mut order)?;
            order.iter().map(|&j| pool[j as usize]).collect()
        }
    })
}

super::op::numbers!(Complex CoreUndersample = "kspace_undersample" by core {});

pub(crate) fn core_plan(_: &CoreUndersample, ctx: &Ctx) -> Result<KPlan<'static>> {
    let h = ctx.shape[2];
    let kept = (1.0 - ctx.theta).max(0.05);
    let n_keep = py_round(finite(kept * h as f64)?).max(1);
    let c = py_round(0.08 * h as f64).max(1) as usize;
    let band = (h.saturating_sub(c)) / 2..(h + c) / 2;
    let remaining = n_keep - band.len() as i64;
    let pool = pool(h, &band);
    let outer: Vec<usize> = if remaining > 0 {
        let perm = permutation(ctx, pool.len())?;
        perm.iter()
            .take(remaining as usize)
            .map(|&j| pool[j])
            .collect()
    } else {
        Vec::new()
    };
    Ok(keep(ctx, band, &outer))
}

/// `_calibrate_bernoulli_scale`: the float32 bisection for `mean(min(c p, 1)) = target`.
fn calibrate(p: &[f32], target: f32) -> f32 {
    let mean = |c: f32| {
        (p.iter().map(|&v| f64::from((c * v).min(1.0))).sum::<f64>() / p.len() as f64) as f32
    };
    let (mut lo, mut hi) = (
        0f32,
        1.0 / p.iter().fold(f32::INFINITY, |m, &v| m.min(v.max(1e-8))),
    );
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if mean(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub(crate) fn vd_2d_plan<'a>(o: &Vd2d, ctx: &Ctx<'a>) -> Result<KPlan<'a>> {
    let (r_max, alpha) = (o.R_max, o.alpha);
    let [_, _, h, w] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, 1, h * w)?;
    let r = 1.0 + (r_max - 1.0) * ctx.theta;
    if r <= 1.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let (ky, kx) = (unit_axis(h), unit_axis(w));
    let mut p = grid(h, w, ctx.threads, |y, x| {
        (1.0 + (kx[x] * kx[x] + ky[y] * ky[y]).sqrt()).powf(-alpha as f32)
    })?;
    let top = peak_abs(&p, |v| v, 0.0);
    p.iter_mut().for_each(|v| *v /= top);
    let n = (h * w) as f64;
    let n_dc = (h.min(5) * w.min(5)) as f64;
    let c = calibrate(&p, ((n / r - n_dc) / n).max(0.0) as f32);
    p.iter_mut().for_each(|q| *q = (c * *q).min(1.0));
    let (cy, cx) = (h / 2, w / 2);
    Ok(KPlan::Bernoulli {
        thr: p,
        u,
        rows: py_slice(cy as i64 - 2, cy as i64 + 3, h),
        cols: py_slice(cx as i64 - 2, cx as i64 + 3, w),
    })
}
