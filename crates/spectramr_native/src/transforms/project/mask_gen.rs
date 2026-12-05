//! `MaskGenerator().generate_mask(mask_type, (h, w), acceleration_factor=R,
//! center_fraction=cf)` (`infrastructure/physics/sampling/mask_generator/generator.py:38`) for
//! every `MaskType`, as a `(h, w)` `u8` mask, composed from `masks/`:
//!
//! - line types (`cartesian_lines` = `uniform_cartesian`, `equispaced`, `gaussian`, `random`,
//!   `variable_density`, `cartesian_peripheral`): `masks::line_sets::LinePlan`, lines along `H`;
//! - `radial`, `spiral`: `masks::traj::{radial, spiral}` rasterised by `traj::bin_indices`;
//! - `sle_kappa`: `masks::sle::{traces, budget_mask}`.
//!
//! The owner's defaults for the knobs a caller does not pass are kept: `decay_power` 2,
//! `std_scale` 2.5, `min_gap` 2, `density_power` 1.5, radial `int(H / R)` spokes of `H` samples,
//! spiral `max(1, int(48 / R))` arms of 4 turns and `2 H` samples, SLE `kappa` 2 with `2 max(h, w)`
//! steps. `cartesian_peripheral` ignores `center_fraction` and skips its default 8 % centre, as
//! the owner's `**kwargs` swallows it.
//!
//! Draws: the owner's random types draw from NumPy's MT19937 (seed 42) or, for `sle_kappa`,
//! torch's global generator; here they draw from `stream` (Philox), so they match in distribution
//! only. Radial, spiral, equispaced and peripheral draw nothing and match the owner's geometry
//! (trajectories to the SLEEF tolerance of `masks::traj`). Peak memory: the mask and, for SLE, one
//! batch of traces.

use super::super::super::core::error::{Error, Result};
use super::super::super::masks::line_draw::random_gap_draw;
use super::super::super::masks::line_sets::LinePlan;
use super::super::super::masks::rules::set_line;
use super::super::super::masks::sle;
use super::super::super::masks::traj;
use super::super::super::rng::Stream;

/// The `MaskType` values (`infrastructure/physics/sampling/mask_type.py:6`).
pub const MASK_TYPES: [&str; 10] = [
    "uniform_cartesian",
    "cartesian_lines",
    "variable_density",
    "radial",
    "spiral",
    "equispaced",
    "gaussian",
    "random",
    "cartesian_peripheral",
    "sle_kappa",
];

fn lines(plan: &LinePlan, chosen: &[i64], h: usize, w: usize, dc: bool) -> Result<Vec<u8>> {
    let mut rows = vec![0u8; h];
    plan.lines_into(chosen, &mut rows)?;
    if dc && rows.iter().all(|&v| v == 0) {
        rows[h / 2] = 1;
    }
    let mut mask = vec![0u8; h * w];
    for (r, _) in rows.iter().enumerate().filter(|(_, v)| **v != 0) {
        set_line(&mut mask, h, w, true, r, 1);
    }
    Ok(mask)
}

fn rasterised(t: &traj::Trajectory, h: usize, w: usize) -> Vec<u8> {
    let (r, c) = traj::bin_indices(t, h, w);
    let mut mask = vec![0u8; h * w];
    for (&y, &x) in r.iter().zip(&c) {
        mask[y as usize * w + x as usize] = 1;
    }
    mask
}

/// `build_sle_budget_mask(2.0, (h, w), n_points, allowed)` with `2 max(h, w)` steps per shot and
/// the owner's 4096-shot cap, drawn from `s`; returns the mask and the shots used.
pub fn sle_budget(
    h: usize,
    w: usize,
    n_points: usize,
    allowed: Option<&[u8]>,
    s: &Stream,
) -> Result<(Vec<u8>, usize)> {
    let steps = 2 * h.max(w);
    let mut mask = vec![0u8; h * w];
    let next = |b: usize| -> Result<(Vec<f32>, Vec<u8>)> {
        let mut inc = vec![0f32; sle::BATCH * steps];
        s.fill_normal_f32((2 * b as u64) << 32, &mut inc)?;
        let mut u = vec![0f32; sle::BATCH * 2];
        s.fill_uniform_f32(((2 * b as u64) + 1) << 32, &mut u)?;
        let flips = u.iter().map(|&v| u8::from(v < 0.5)).collect();
        Ok((sle::traces(2.0, steps, &inc)?, flips))
    };
    let shots = sle::budget_mask(h, w, n_points, allowed, steps, 4096, next, &mut mask)?;
    Ok((mask, shots))
}

fn sle_mask(h: usize, w: usize, r: f64, s: &Stream) -> Result<Vec<u8>> {
    let n_points = ((h * w) as f64 / r.max(1.0)).round_ties_even().max(1.0) as usize;
    sle_budget(h, w, n_points, None, s).map(|(m, _)| m)
}

/// The `(h, w)` mask of `kind` at acceleration `r` and centre fraction `cf`, drawn from `s`.
pub fn generate(kind: &str, h: usize, w: usize, r: f64, cf: f64, s: &Stream) -> Result<Vec<u8>> {
    match kind {
        "uniform_cartesian" | "cartesian_lines" => {
            let p = LinePlan::cartesian_lines(h, cf, r, 2.0);
            lines(&p, &p.draw(s, 0)?, h, w, false)
        }
        "equispaced" => lines(&LinePlan::equispaced(h, cf, r), &[], h, w, false),
        "gaussian" => {
            let p = LinePlan::gaussian(h, cf, r, 2.5);
            lines(&p, &p.draw(s, 0)?, h, w, false)
        }
        "variable_density" => {
            let p = LinePlan::variable_density(h, cf, r, 1.5);
            lines(&p, &p.draw(s, 0)?, h, w, true)
        }
        "random" => {
            let p = LinePlan::random(h, cf, r);
            let mut rows = vec![0u8; h];
            p.lines_with(&random_gap_draw(&p, 2, s, 0)?, &mut rows)?;
            let mut mask = vec![0u8; h * w];
            for (l, _) in rows.iter().enumerate().filter(|(_, v)| **v != 0) {
                set_line(&mut mask, h, w, true, l, 1);
            }
            Ok(mask)
        }
        "cartesian_peripheral" => lines(&LinePlan::peripheral(h, 0.08, r), &[], h, w, false),
        "radial" => {
            let spokes = (h as f64 / r) as usize;
            Ok(rasterised(&traj::radial(h, spokes, false), h, w))
        }
        "spiral" => {
            let arms = ((48.0 / r) as usize).max(1);
            Ok(rasterised(&traj::spiral(arms, 4.0, 2 * h, false), h, w))
        }
        "sle_kappa" => sle_mask(h, w, r, s),
        other => Err(Error::Value(format!("Unknown mask type: {other}"))),
    }
}
