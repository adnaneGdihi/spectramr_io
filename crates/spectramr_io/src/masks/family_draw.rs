//! [`Family::draw`]: the draws of one sample from a `rng::Stream` (see `family.rs` for the
//! sub-stream layout), and CAVA's ranking from its uniform jitter. Distribution-equal to the
//! owners' draws; ties break by index where torch's sort leaves them unspecified.

use super::super::core::error::{Error, Result};
use super::super::rng::Stream;
use super::family::{Draws, Family};
use super::family_table::cava_table;
use super::points::{core_disc, random_cartesian_ranking};
use super::poisson_disk;
use super::rules::{AcsRule, acs_lines, budget, center_patch, lines_of};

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
        match self.clone() {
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
            }
            | Family::MultiMask {
                rows,
                center_fraction,
                ..
            } => {
                let n = lines(rows);
                let band = acs_lines(n, center_fraction, AcsRule::RoundFromEdge { min: 1 });
                d.perm = perm(s, index, 0, n - band.len())?;
                d.budget = perm(s, index, 1, n)?;
            }
            Family::VdCartesian1d { rows, .. } => {
                d.ranking = weighted(s, index, 0, &self.table(h, w)?)?;
                d.budget = perm(s, index, 1, lines(rows))?;
            }
            Family::Vd2dGaussian { .. } => {
                d.ranking = weighted(s, index, 0, &self.table(h, w)?)?;
                d.budget = perm(s, index, 1, total)?;
            }
            Family::VariableDensity {
                core_fraction,
                fraction,
                ..
            } => {
                let (_, inside) = core_disc(h, w, core_fraction);
                // Only the top `budget` bins are read; the core disc heads the ranking.
                let need =
                    budget(total, fraction).saturating_sub(inside.iter().filter(|&&c| c).count());
                d.ranking = weighted_head(s, index, 0, &self.table(h, w)?, need)?;
            }
            Family::DensityNested { .. } => {
                d.ranking = weighted(s, index, 0, &self.table(h, w)?)?;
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
            Family::PoissonDisk {
                center_fraction,
                fraction,
                min_radius,
                max_density,
            } => {
                let patch = total - free_count(h, w, center_fraction)?;
                let need = budget(total, fraction).saturating_sub(patch);
                let knobs = (center_fraction, min_radius, max_density);
                d.ranking = poisson_disk::master((h, w), knobs, need, s, index)?;
                d.budget = perm(s, index, 1, total)?;
            }
            // The ordering is a function of the grid alone; `mask_into` shares its ladder.
            Family::Trajectory { .. }
            | Family::PartialFourier { .. }
            | Family::LowPass { .. }
            | Family::LearnedPattern { .. } => {}
        }
        Ok(d)
    }
}

/// CAVA's ranking: `family_table::cava_table` plus `1e-7` uniform jitter, sorted descending
/// with ties in index order.
pub fn cava_order(h: usize, w: usize, patch: &[u8], uniform: &[f32]) -> Vec<i64> {
    let p = cava_table(h, w, patch);
    let score: Vec<f32> = p.iter().zip(uniform).map(|(&v, &u)| v + u * 1e-7).collect();
    let mut idx: Vec<i64> = (0..(h * w) as i64).collect();
    idx.sort_by(|&a, &b| score[b as usize].total_cmp(&score[a as usize]));
    idx
}
