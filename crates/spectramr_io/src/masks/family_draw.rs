//! [`Family::draw`]: the draws of one sample from a `rng::Stream` (see `family.rs` for the
//! sub-stream layout), and CAVA's ranking from its uniform jitter. Distribution-equal to the
//! owners' draws; ties break by index where torch's sort leaves them unspecified.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::axis::linspace_f32;
use super::super::rng::Stream;
use super::family::{Draws, Family};
use super::line_sets::{gaussian_weights, variable_density_weights};
use super::points::{core_disc, patch_ranked, random_cartesian_ranking};
use super::rules::{AcsRule, acs_lines, budget, center_patch, lines_of, py_round, radius_grid};

fn perm(s: &Stream, index: u64, slot: u64, n: usize) -> Result<Vec<i64>> {
    s.permutation_i64(index * 4 + slot, n)
}

/// A weighted order of every positive weight (sampling without replacement to exhaustion).
fn weighted(s: &Stream, index: u64, slot: u64, w: &[f64]) -> Result<Vec<i64>> {
    weighted_head(s, index, slot, w, usize::MAX)
}

/// The first `limit` picks of [`weighted`]: the same prefix, without ordering the rest.
fn weighted_head(s: &Stream, index: u64, slot: u64, w: &[f64], limit: usize) -> Result<Vec<i64>> {
    let mut o = vec![0u64; w.iter().filter(|&&v| v > 0.0).count().min(limit)];
    s.sample_weighted_into(index * 4 + slot, w, &mut o)?;
    Ok(o.into_iter().map(|v| v as i64).collect())
}

/// `1 / (1 + (r / (r_max 0.3))^p)` in float32, torch's `pow` fast path at 2.
fn density(r: &[f32], r_max: f64, p: f64) -> Vec<f64> {
    let d = (r_max * 0.3) as f32;
    r.iter()
        .map(|&v| {
            let q = v / d;
            let q = if p == 2.0 { q * q } else { q.powf(p as f32) };
            f64::from(1.0 / (1.0 + q))
        })
        .collect()
}

pub fn free_count(h: usize, w: usize, fraction: f64) -> Result<usize> {
    let mut m = vec![0u8; h * w];
    center_patch(&mut m, h, w, fraction)?;
    Ok(m.iter().filter(|&&v| v == 0).count())
}

impl Family {
    /// The draws of sample `index` from `s` (distribution-equal to the owner's).
    pub fn draw(&self, h: usize, w: usize, s: &Stream, index: u64) -> Result<Draws> {
        if index >= 1 << 32 {
            return Err(Error::Value(format!("draw index {index} exceeds 2^32")));
        }
        let total = h * w;
        let lines = |rows: bool| lines_of(h, w, rows).0;
        let mut d = Draws::default();
        match *self {
            Family::RandomCartesian { core_fraction, .. } => {
                let mut u = vec![0f32; total];
                s.fill_uniform_f32(index << 32, &mut u)?;
                d.ranking = random_cartesian_ranking(h, w, core_fraction, &u)?;
            }
            Family::Linear { core_fraction, .. } => {
                d.perm = perm(s, index, 0, free_count(h, w, core_fraction)?)?
            }
            Family::Nested { .. } => d.perm = perm(s, index, 0, total)?,
            Family::UniformCartesian {
                rows,
                center_fraction,
                ..
            } => {
                let n = lines(rows);
                let band = acs_lines(n, center_fraction, AcsRule::RoundFromEdge { min: 1 });
                d.perm = perm(s, index, 0, n - band.len())?;
                d.budget = perm(s, index, 1, n)?;
            }
            Family::VdCartesian1d {
                rows,
                center_fraction,
                density_power,
                ..
            } => {
                let n = lines(rows);
                let raw = variable_density_weights(n, density_power);
                let sum: f64 = raw.iter().sum();
                let mut wts: Vec<f64> = raw.iter().map(|&v| f64::from((v / sum) as f32)).collect();
                let k = py_round(n as f64 * center_fraction).max(1);
                let start = (n as i64 - k).div_euclid(2);
                for l in start.max(0)..(start + k).min(n as i64) {
                    wts[l as usize] = 0.0;
                }
                d.ranking = weighted(s, index, 0, &wts)?;
                d.budget = perm(s, index, 1, n)?;
            }
            Family::Vd2dGaussian {
                core_fraction,
                sigma_scaling,
                ..
            } => {
                let std_scale = 1.0 / (sigma_scaling * 0.5 + 0.01);
                let norm = |v: Vec<f64>| {
                    let t: f64 = v.iter().sum();
                    v.into_iter().map(|x| x / t).collect::<Vec<_>>()
                };
                let (py, px) = (
                    norm(gaussian_weights(h, std_scale)),
                    norm(gaussian_weights(w, std_scale)),
                );
                let mut wts: Vec<f64> = (0..total)
                    .map(|i| f64::from((py[i / w] * px[i % w]) as f32))
                    .collect();
                patch_ranked(h, w, core_fraction)?
                    .iter()
                    .for_each(|&i| wts[i as usize] = 0.0);
                d.ranking = weighted(s, index, 0, &wts)?;
                d.budget = perm(s, index, 1, total)?;
            }
            Family::VariableDensity {
                core_fraction,
                fraction,
                density_power,
            } => {
                let r = radius_grid(h, w);
                let r_max = (((h / 2) * (h / 2) + (w / 2) * (w / 2)) as f64).sqrt();
                let mut wts = density(&r, r_max, density_power);
                let (_, inside) = core_disc(h, w, core_fraction);
                wts.iter_mut()
                    .zip(&inside)
                    .filter(|(_, c)| **c)
                    .for_each(|(v, _)| *v = 0.0);
                // Only the top `budget` bins are read; the core disc heads the ranking.
                let need =
                    budget(total, fraction).saturating_sub(inside.iter().filter(|&&c| c).count());
                d.ranking = weighted_head(s, index, 0, &wts, need)?;
            }
            Family::DensityNested {
                line_rows,
                core_fraction,
                density_power,
                ..
            } => {
                let (r, bound) = match line_rows {
                    None => (
                        radius_grid(h, w),
                        ((total as f64 * core_fraction).max(1.0) / std::f64::consts::PI).sqrt(),
                    ),
                    Some(rows) => {
                        let n = lines(rows);
                        let dc = (n / 2) as f32;
                        (
                            (0..n).map(|l| (l as f32 - dc).abs()).collect(),
                            (n as f64 * core_fraction).max(1.0) / 2.0,
                        )
                    }
                };
                let r_max = f64::from(r.iter().copied().fold(0f32, f32::max).max(1.0));
                let mut wts = density(&r, r_max, density_power);
                let b = bound as f32;
                wts.iter_mut()
                    .zip(&r)
                    .filter(|(_, v)| **v <= b)
                    .for_each(|(x, _)| *x = 0.0);
                d.ranking = weighted(s, index, 0, &wts)?;
            }
            Family::Cava {
                center_fraction, ..
            } => {
                let mut m = vec![0u8; total];
                center_patch(&mut m, h, w, center_fraction)?;
                let mut u = vec![0f32; total];
                s.fill_uniform_f32(index << 32, &mut u)?;
                d.ranking = cava_order(h, w, &m, &u);
                d.budget = perm(s, index, 1, total)?;
            }
            Family::LearnedFallback { fraction } => {
                d.perm = perm(s, index, 0, free_count(h, w, 0.04f64.max(fraction * 0.1))?)?;
                d.budget = perm(s, index, 1, total)?;
            }
            Family::PartialFourier { .. } | Family::LowPass { .. } => {}
        }
        Ok(d)
    }
}

/// CAVA's ranking: `exp(-5 r)` on the `[-1, 1]` grid, zero on the centre patch, normalised, plus
/// `1e-7` uniform jitter, sorted descending with ties in index order.
pub fn cava_order(h: usize, w: usize, patch: &[u8], uniform: &[f32]) -> Vec<i64> {
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut p: Vec<f32> = (0..h * w)
        .map(|i| {
            let (y, x) = (ys[i / w], xs[i % w]);
            if patch[i] != 0 {
                0.0
            } else {
                ((y * y + x * x).sqrt() * -5.0).exp()
            }
        })
        .collect();
    let sum: f32 = p.iter().sum();
    if sum > 0.0 {
        p.iter_mut().for_each(|v| *v /= sum);
    }
    let score: Vec<f32> = p.iter().zip(uniform).map(|(&v, &u)| v + u * 1e-7).collect();
    let mut idx: Vec<i64> = (0..(h * w) as i64).collect();
    idx.sort_by(|&a, &b| score[b as usize].total_cmp(&score[a as usize]));
    idx
}
