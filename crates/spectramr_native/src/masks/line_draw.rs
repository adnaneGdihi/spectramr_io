//! The line draws from a `rng::Stream`: [`LinePlan::draw`] (a weighted order or a permutation
//! prefix, as the owners' `choice(p=, replace=False)`, `multinomial` and `randperm`) and
//! `_generate_random`'s min-gap pass with its uniform top-up. Distribution-equal to the owners.

use super::super::core::error::Result;
use super::super::rng::Stream;
use super::line_sets::LinePlan;

impl LinePlan {
    /// The candidates of draw `index` from `s`: a weighted order (NumPy's `choice(p=,
    /// replace=False)`, torch's `multinomial`) or a permutation prefix (`randperm`, `choice`).
    pub fn draw(&self, s: &Stream, index: u64) -> Result<Vec<i64>> {
        if self.take_all || self.count == 0 {
            return Ok(Vec::new());
        }
        let mut o = vec![0u64; self.count];
        match &self.weights {
            Some(w) => s.sample_weighted_into(index, w, &mut o)?,
            None => {
                let mut p = vec![0u64; self.candidates.len()];
                s.permutation_into(index, &mut p)?;
                o.copy_from_slice(&p[..self.count.min(p.len())]);
            }
        }
        Ok(o.into_iter().map(|v| v as i64).collect())
    }
}

/// `_generate_random`'s draws from `s`: the candidates shuffled, then the min-gap pass topped up
/// by a uniform choice of the rest (ascending). Returns the outer lines.
pub fn random_gap_draw(plan: &LinePlan, min_gap: i64, s: &Stream, index: u64) -> Result<Vec<i64>> {
    let mut p = vec![0u64; plan.candidates.len()];
    s.permutation_into(2 * index, &mut p)?;
    let shuffled: Vec<i64> = p.iter().map(|&i| plan.candidates[i as usize]).collect();
    let first = random_gap_lines(&shuffled, plan.count, min_gap, &[]);
    let rest: Vec<i64> = plan
        .candidates
        .iter()
        .copied()
        .filter(|l| !first.contains(l))
        .collect();
    let need = plan.count.saturating_sub(first.len()).min(rest.len());
    let mut q = vec![0u64; rest.len()];
    s.permutation_into(2 * index + 1, &mut q)?;
    let extra: Vec<i64> = q[..need].iter().map(|&i| rest[i as usize]).collect();
    Ok(random_gap_lines(&shuffled, plan.count, min_gap, &extra))
}

/// `_generate_random`'s outer lines: accept `shuffled` lines (the candidates in the owner's
/// shuffled order) at least `min_gap` from every accepted one, up to `count`; `extra` (drawn
/// uniformly from the rest) tops up when the gap leaves too few. Returns the accepted lines.
pub fn random_gap_lines(shuffled: &[i64], count: usize, min_gap: i64, extra: &[i64]) -> Vec<i64> {
    let mut picked: Vec<i64> = Vec::new();
    for &l in shuffled {
        if picked.len() >= count {
            break;
        }
        if picked.iter().all(|&s| (l - s).abs() >= min_gap) {
            picked.push(l);
        }
    }
    if picked.len() < count {
        picked.extend(extra.iter().take(count - picked.len()));
    }
    picked
}
