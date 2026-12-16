//! Schramm-Loewner shots (`data/transforms/sle_trajectory.py`): the slit-map traces, their raster
//! and the multi-shot budget mask that `MaskGenerator._generate_sle_kappa` and the loader's
//! `sle_kappa` pattern draw.
//!
//! Equivalence: the raster and the budget union are bitwise given the owner's traces and flips.
//! The traces follow the owner's float64 recurrence with CPython's `cmath.sqrt` algorithm (torch's
//! complex128 `sqrt` agreed with it on every value measured); the float64 `hypot` and `sqrt` are
//! libm's. Cost: `O(traces * steps^2)` complex operations; peak memory: one batch of 16 traces in
//! complex128 plus the `(h, w)` mask.

use super::super::core::error::{Error, Result};
use super::super::rng::Stream;
use super::rules::{self, AcsRule, acs_lines, expand_lines};
use num_complex::Complex64;

/// Traces drawn per batch while a budget is filled (`_BUDGET_BATCH`).
pub const BATCH: usize = 16;

/// The kappa and the shot cap of the owner's `build_sle_budget_mask` call (`sle_budget`).
pub const KAPPA: f64 = 2.0;
pub const MAX_TRACES: usize = 4096;

/// CPython's `cmath.sqrt` on finite input (the slit maps never reach the special values).
fn csqrt(z: Complex64) -> Complex64 {
    if z.re == 0.0 && z.im == 0.0 {
        return Complex64::new(0.0, z.im);
    }
    let (ax, ay) = (z.re.abs(), z.im.abs());
    let s = if ax < f64::MIN_POSITIVE && ay < f64::MIN_POSITIVE {
        let ax = ax * 2f64.powi(53);
        (ax + crate::kernels::math::Real::hypot(ax, ay * 2f64.powi(53))).sqrt() * 2f64.powi(-27)
    } else {
        let ax = ax / 8.0;
        2.0 * (ax + crate::kernels::math::Real::hypot(ax, ay / 8.0)).sqrt()
    };
    let d = ay / (2.0 * s);
    if z.re >= 0.0 {
        Complex64::new(s, d.copysign(z.im))
    } else {
        Complex64::new(d, s.copysign(z.im))
    }
}

/// `sample_sle_traces(kappa, n_steps, n_traces)` from the owner's `(n_traces, n_steps)` float32
/// normal increments: `(n_traces, n_steps + 1, 2)` float32 tips, row 0 the origin.
pub fn traces(kappa: f64, n_steps: usize, increments: &[f32]) -> Result<Vec<f32>> {
    if !(0.0..8.0).contains(&kappa) || n_steps == 0 || !increments.len().is_multiple_of(n_steps) {
        return Err(Error::Value(format!(
            "kappa {kappa} must lie in [0, 8) and {} increments split into rows of {n_steps}",
            increments.len()
        )));
    }
    let dt = 1.0 / n_steps as f64;
    let (eps, scale) = (2.0 * dt.sqrt(), (kappa * dt).sqrt());
    let mut out = vec![0f32; increments.len() / n_steps * (n_steps + 1) * 2];
    for (row, tip) in increments
        .chunks_exact(n_steps)
        .zip(out.chunks_exact_mut((n_steps + 1) * 2))
    {
        let mut acc = 0.0;
        let u: Vec<f64> = row
            .iter()
            .map(|&x| {
                acc += f64::from(x);
                scale * acc
            })
            .collect();
        let mut z: Vec<Complex64> = u.iter().map(|&d| Complex64::new(d, eps)).collect();
        for j in (0..n_steps.saturating_sub(1)).rev() {
            for v in &mut z[j + 1..] {
                let (a, b) = (v.re - u[j], v.im - 0.0);
                let w = csqrt(Complex64::new(
                    a * a - b * b - eps * eps,
                    (a * b + b * a) - 0.0,
                ));
                let w = if w.im < 0.0 { -w } else { w };
                *v = Complex64::new(u[j] + w.re, 0.0 + w.im);
            }
        }
        for (k, v) in z.iter().enumerate() {
            tip[2 * (k + 1)] = v.re as f32;
            tip[2 * (k + 1) + 1] = v.im as f32;
        }
    }
    Ok(out)
}

/// `_raster_indices`: each trace scaled to fill the `(h, w)` grid, mirrored per axis by `flips`
/// (`(n_traces, 2)`, x then y), as linear bin indices in trace order.
pub fn raster(traces: &[f32], points: usize, flips: &[u8], h: usize, w: usize) -> Vec<usize> {
    let mut lin = Vec::with_capacity(traces.len() / 2);
    for (t, tr) in traces.chunks_exact(points * 2).enumerate() {
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in tr.as_chunks::<2>().0 {
            for c in 0..2 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
            }
        }
        let span = [(hi[0] - lo[0]).max(1e-6), (hi[1] - lo[1]).max(1e-6)];
        let idx = |v: f32, c: usize, n: usize| {
            let unit = (v - lo[c]) / span[c];
            let unit = if flips[2 * t + c] != 0 {
                1.0 - unit
            } else {
                unit
            };
            ((unit * (n - 1) as f32) as i64).clamp(0, n as i64 - 1) as usize
        };
        lin.extend(
            tr.as_chunks::<2>()
                .0
                .iter()
                .map(|p| idx(p[1], 1, h) * w + idx(p[0], 0, w)),
        );
    }
    lin
}

/// `build_sle_budget_mask`: exactly `n_points` bins of `allowed` (all when `None`), filled by
/// batches of [`BATCH`] shots from `next(b) -> (traces, flips)`; returns the shots used.
#[allow(clippy::too_many_arguments)]
pub fn budget_mask(
    h: usize,
    w: usize,
    n_points: usize,
    allowed: Option<&[u8]>,
    steps: usize,
    max_traces: usize,
    mut next: impl FnMut(usize) -> Result<(Vec<f32>, Vec<u8>)>,
    out: &mut [u8],
) -> Result<usize> {
    super::rules::plane(out, h, w)?;
    let eligible = |i: usize| allowed.is_none_or(|a| a[i] != 0);
    let free = (0..h * w).filter(|&i| eligible(i)).count();
    if n_points > free {
        return Err(Error::Value(format!(
            "n_points={n_points} exceeds the {free} allowed bins."
        )));
    }
    out.fill(0);
    let (mut count, mut used, mut batch) = (0, 0, 0);
    while count < n_points {
        if used >= max_traces {
            return Err(Error::Runtime(format!(
                "SLE budget mask reached {count}/{n_points} bins after {max_traces} shots"
            )));
        }
        let (tr, flips) = next(batch)?;
        batch += 1;
        let lin = raster(&tr, steps + 1, &flips, h, w);
        let mut last_shot = None;
        for (k, &b) in lin.iter().enumerate() {
            if count == n_points {
                break;
            }
            if eligible(b) && out[b] == 0 {
                out[b] = 1;
                count += 1;
                last_shot = Some(k / (steps + 1));
            }
        }
        used += match last_shot {
            Some(s) if count >= n_points => s + 1,
            _ => BATCH,
        };
    }
    Ok(used)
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
        let mut inc = vec![0f32; BATCH * steps];
        s.fill_normal_f32((2 * b as u64) << 32, &mut inc)?;
        let mut u = vec![0f32; BATCH * 2];
        s.fill_uniform_f32(((2 * b as u64) + 1) << 32, &mut u)?;
        let flips = u.iter().map(|&v| u8::from(v < 0.5)).collect();
        Ok((traces(KAPPA, steps, &inc)?, flips))
    };
    let shots = budget_mask(h, w, n_points, allowed, steps, MAX_TRACES, next, &mut mask)?;
    Ok((mask, shots))
}

/// The SLE mask: a fully sampled centred `round(h cf) x round(w cf)` calibration box with DC
/// (`center_patch` at area `cf^2`), then the rest of the `h w / R` budget from the traces outside
/// it. A box larger than the budget is kept whole, so the total is then the box.
pub fn calibrated_mask(h: usize, w: usize, r: f64, cf: f64, s: &Stream) -> Result<Vec<u8>> {
    let n_points = ((h * w) as f64 / r.max(1.0)).round_ties_even().max(1.0) as usize;
    let mut mask = vec![0u8; h * w];
    let calib = rules::center_patch(&mut mask, h, w, cf * cf)?;
    let rest = n_points.saturating_sub(calib);
    if rest > 0 {
        let allowed: Vec<u8> = mask.iter().map(|&v| u8::from(v == 0)).collect();
        let (drawn, _) = sle_budget(h, w, rest, Some(&allowed), s)?;
        mask.iter_mut().zip(&drawn).for_each(|(m, &d)| *m |= d);
    }
    Ok(mask)
}

/// The loader's SLE mask: the `TruncSymmetric` band of `n` lines (`n1` for `rows`, else `n2`) and
/// exactly `int(outer / R)` lines' worth of SLE bins outside it; returns the mask and the shots.
pub fn loader_mask(
    n1: usize,
    n2: usize,
    rows: bool,
    cf: f64,
    r: f64,
    s: &Stream,
) -> Result<(Vec<u8>, usize)> {
    let (n, other) = if rows { (n1, n2) } else { (n2, n1) };
    let band = acs_lines(n, cf, AcsRule::TruncSymmetric);
    let mut lines = vec![0u8; n];
    band.clone().for_each(|l| lines[l] = 1);
    let acs = expand_lines(&lines, n1, n2, rows);
    let outer = n - band.len();
    let budget = if r > 0.0 {
        (outer as f64 / r) as usize
    } else {
        0
    };
    let allowed: Vec<u8> = acs.iter().map(|&v| u8::from(v == 0)).collect();
    let (sle, shots) = sle_budget(n1, n2, budget * other, Some(&allowed), s)?;
    Ok((acs.iter().zip(&sle).map(|(&a, &b)| a | b).collect(), shots))
}
