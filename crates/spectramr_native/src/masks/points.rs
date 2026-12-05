//! The accelerator families that rank single k-space bins (`sampling/accelerators/*.py`), on one
//! `(h, w)` plane. Each takes the owner's resolved budget fraction and core fraction (the schedule
//! and `_guaranteed_core_fraction` stay with the caller) and the owner's drawn ranking, so the
//! geometry is bitwise for a given draw; `family.rs` draws those rankings from a `rng::Stream`.

use super::super::core::error::{Error, Result};
use super::rank::{ensure_budget, scatter_points, stable_by_key};
use super::rules::{budget, center_patch, plane, py_round, radius_grid};

/// The core disc of `core_fraction` of the area, bins centre-out (stable by radius), and the
/// flag per bin: `_core_disc` of `variable_density.py` and `_ranking` of `density_nested.py`.
pub fn core_disc(h: usize, w: usize, core_fraction: f64) -> (Vec<i64>, Vec<bool>) {
    let r = radius_grid(h, w);
    let bound = ((h * w) as f64 * core_fraction).max(1.0) / std::f64::consts::PI;
    let bound = bound.sqrt() as f32;
    let inside: Vec<bool> = r.iter().map(|&d| d <= bound).collect();
    let core = (0..(h * w) as i64)
        .filter(|&i| inside[i as usize])
        .collect();
    (stable_by_key(core, |i| r[i as usize]), inside)
}

/// `head ++ tail[..total - head.len()]`, the ranking the disc heads.
fn headed(head: Vec<i64>, tail: &[i64], total: usize) -> Result<Vec<i64>> {
    let rest = total.saturating_sub(head.len());
    if tail.len() < rest {
        return Err(Error::Value(format!(
            "ranking holds {} bins after the core, the plane needs {rest}",
            tail.len()
        )));
    }
    Ok([head, tail[..rest].to_vec()].concat())
}

/// `RandomCartesianKSpaceAccelerator`: the top `budget(fraction)` of `ranking`, the owner's
/// `argsort(scores, descending=True)` (`random_cartesian_ranking` builds one from scores).
pub fn random_cartesian(
    h: usize,
    w: usize,
    fraction: f64,
    ranking: &[i64],
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    scatter_points(out, ranking, budget(h * w, fraction))
}

/// The owner's scores: a centre-out grade in `[1.5, 2]` inside the ACS disc, `uniform` outside,
/// ranked descending with ties in index order (torch leaves the tie order unspecified).
pub fn random_cartesian_ranking(
    h: usize,
    w: usize,
    core_fraction: f64,
    uniform: &[f32],
) -> Result<Vec<i64>> {
    if uniform.len() != h * w {
        return Err(Error::Value(format!(
            "{} scores for {h}x{w}",
            uniform.len()
        )));
    }
    let r = radius_grid(h, w);
    let acs = (((h * w) as f64 * core_fraction).max(1.0) / std::f64::consts::PI).sqrt();
    let (bound, denom) = (acs as f32, acs.max(1e-8) as f32);
    let score: Vec<f32> = r
        .iter()
        .zip(uniform)
        .map(|(&d, &u)| {
            if d <= bound {
                2.0 - 0.5 * (d / denom).min(1.0)
            } else {
                u
            }
        })
        .collect();
    Ok(stable_by_key((0..(h * w) as i64).collect(), |i| {
        -score[i as usize]
    }))
}

/// `LinearKSpaceAccelerator`: the centre patch, then `perm` (a permutation of the bins the patch
/// left empty, ascending) picks the rest of the budget.
pub fn linear(
    h: usize,
    w: usize,
    core_fraction: f64,
    fraction: f64,
    perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    let sampled = center_patch(out, h, w, core_fraction)? as i64;
    let remaining = py_round((h * w) as f64 * fraction).max(1) - sampled;
    if remaining > 0 {
        pick_unsampled(out, perm, remaining as usize)?;
    }
    Ok(())
}

/// `out[unsampled[perm[..k]]] = 1`, `unsampled` the empty bins in ascending order.
fn pick_unsampled(out: &mut [u8], perm: &[i64], k: usize) -> Result<()> {
    let free: Vec<usize> = (0..out.len()).filter(|&i| out[i] == 0).collect();
    if free.is_empty() {
        return Ok(());
    }
    if perm.len() != free.len() {
        return Err(Error::Value(format!(
            "permutation of {} for {} unsampled bins",
            perm.len(),
            free.len()
        )));
    }
    for &p in &perm[..k.min(perm.len())] {
        let i = *usize::try_from(p)
            .ok()
            .and_then(|p| free.get(p))
            .ok_or_else(|| Error::Index(format!("index {p} out of range for {}", free.len())))?;
        out[i] = 1;
    }
    Ok(())
}

/// `NestedKSpaceAccelerator`: the centre patch, then the first bins of `perm` (a permutation of
/// all bins) the patch did not hold, up to `max(1, min(round(total f), total))`.
pub fn nested(
    h: usize,
    w: usize,
    core_fraction: f64,
    fraction: f64,
    perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    let total = h * w;
    let keep = py_round(total as f64 * fraction).min(total as i64).max(1);
    let kept = center_patch(out, h, w, core_fraction)? as i64;
    if keep - kept > 0 {
        if perm.len() != total || perm.iter().any(|&p| !(0..total as i64).contains(&p)) {
            return Err(Error::Value(format!(
                "perm is not a permutation of {total} bins"
            )));
        }
        let free: Vec<i64> = perm
            .iter()
            .copied()
            .filter(|&p| out.get(p as usize) == Some(&0))
            .collect();
        scatter_points(out, &free, (keep - kept) as usize)?;
    }
    Ok(())
}

/// `VariableDensityKSpaceAccelerator`: the core disc centre-out, then `periphery` (the owner's
/// Gumbel-top-k permutation of the density outside it), top `budget(fraction)`.
pub fn variable_density(
    h: usize,
    w: usize,
    core_fraction: f64,
    fraction: f64,
    periphery: &[i64],
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    let ranking = headed(core_disc(h, w, core_fraction).0, periphery, h * w)?;
    scatter_points(out, &ranking, budget(h * w, fraction))
}

/// `VDCartesian2DGaussianAccelerator`: the centre patch ranked by radius, then `perm` (the
/// owner's multinomial order of the Gaussian outside it), top `max(1, round(total e))` with
/// `e = max(fraction, core_fraction)`, then the point budget with `budget_perm`.
pub fn vd_2d_gaussian(
    h: usize,
    w: usize,
    core_fraction: f64,
    fraction: f64,
    perm: &[i64],
    budget_perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    let acs = patch_ranked(h, w, core_fraction)?;
    let effective = fraction.max(core_fraction);
    let desired = py_round((h * w) as f64 * effective).max(1);
    let ranking = [acs, perm.to_vec()].concat();
    plane(out, h, w)?;
    scatter_points(out, &ranking, desired as usize)?;
    ensure_budget(out, h, w, desired, None, budget_perm)
}

/// The bins of a centre patch of `fraction`, ordered by radius (stable): `_acs_ranked`.
pub fn patch_ranked(h: usize, w: usize, fraction: f64) -> Result<Vec<i64>> {
    let mut patch = vec![0u8; h * w];
    center_patch(&mut patch, h, w, fraction)?;
    let r = radius_grid(h, w);
    let acs = (0..(h * w) as i64)
        .filter(|&i| patch[i as usize] != 0)
        .collect();
    Ok(stable_by_key(acs, |i| r[i as usize]))
}

/// `VDCartesianCAVAAccelerator`: the centre patch, then the first `remaining` of `order` (the
/// owner's descending sort of `exp(-5 r)` plus jitter), then the point budget.
pub fn cava(
    h: usize,
    w: usize,
    center_fraction: f64,
    fraction: f64,
    order: &[i64],
    budget_perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    let desired = py_round((h * w) as f64 * fraction).max(1);
    let remaining = desired - center_patch(out, h, w, center_fraction)? as i64;
    if remaining > 0 {
        scatter_points(out, order, remaining as usize)?;
    }
    ensure_budget(out, h, w, desired, None, budget_perm)
}

/// `LearnedPatternAccelerator`'s fallback when no pattern file is configured: a centre patch of
/// `max(0.04, f / 10)`, `perm` over the empty bins, then the point budget.
pub fn learned_fallback(
    h: usize,
    w: usize,
    fraction: f64,
    perm: &[i64],
    budget_perm: &[i64],
    out: &mut [u8],
) -> Result<()> {
    let desired = py_round((h * w) as f64 * fraction).max(1);
    center_patch(out, h, w, 0.04f64.max(fraction * 0.1))?;
    let current = out.iter().filter(|&&v| v != 0).count() as i64;
    if desired - current > 0 {
        pick_unsampled(out, perm, (desired - current) as usize)?;
    }
    ensure_budget(out, h, w, desired, None, budget_perm)
}
