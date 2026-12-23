//! One-dimensional line masks: the static `MaskGenerator` line families
//! (`mask_generator/{cartesian,density}.py`), the loader's `PhysicsInformedMasking` lines
//! (`tio_physics.py`) and the 1-D repetition pair (`complementary_rep_masking.py`).
//!
//! Each family is a [`LinePlan`]: its ACS band, the candidate lines, their weights and how many
//! are drawn, all exact. The draw (`rng::Stream` in `family.rs`, or the owner's own draw
//! injected) picks candidates; [`LinePlan::lines_into`] writes the `(n,)` line mask. The owners
//! expand it differently: `MaskGenerator` to `(H, W)` rows, the loader to `(W, H)` along its
//! declared axis, the repetition pair keeps `(W,)`; `rules::set_line` expands.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::elementwise::npow;
use super::rules::{AcsRule, acs_lines, py_round};
use std::ops::Range;

/// What a line family draws: the band always kept, the candidates, their weights (`None`:
/// uniform), the draw size, and whether the budget covers every candidate (no draw at all).
#[derive(Clone, Debug, PartialEq)]
pub struct LinePlan {
    pub n: usize,
    pub band: Range<usize>,
    pub candidates: Vec<i64>,
    pub weights: Option<Vec<f64>>,
    pub count: usize,
    pub take_all: bool,
}

/// `np.linspace(-1, 1, n)`: `i * (2 / (n - 1)) - 1`, the last value exactly 1.
pub fn linspace_pm1(n: usize) -> Vec<f64> {
    if n < 2 {
        return vec![-1.0; n];
    }
    let step = 2.0 / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + -1.0).collect();
    v[n - 1] = 1.0;
    v
}

/// `pdf.get_gaussian_pdf(n, std_scale)` before normalisation.
pub fn gaussian_weights(n: usize, std_scale: f64) -> Vec<f64> {
    let sigma = 1.0 / std_scale;
    let two_s2 = 2.0 * (sigma * sigma);
    linspace_pm1(n)
        .iter()
        .map(|&x| (-(x * x) / two_s2).exp())
        .collect()
}

/// `pdf.get_variable_density_pdf(n, p)` before normalisation: `(1 - |i - n//2| / (n//2))^p`.
pub fn variable_density_weights(n: usize, power: f64) -> Vec<f64> {
    let c = (n / 2) as f64;
    (0..n)
        .map(|i| npow(1.0 - (i as f64 - c).abs() / c, power))
        .collect()
}

fn outside(n: usize, band: &Range<usize>) -> Vec<i64> {
    (0..n as i64)
        .filter(|&i| !band.contains(&(i as usize)))
        .collect()
}

impl LinePlan {
    fn build(
        n: usize,
        band: Range<usize>,
        pool: Vec<i64>,
        w: Option<&[f64]>,
        count: usize,
    ) -> Self {
        // An all-zero subset is drawn uniformly, as the owners renormalise it.
        let weights = w
            .map(|w| pool.iter().map(|&i| w[i as usize]).collect::<Vec<f64>>())
            .filter(|v| v.iter().sum::<f64>() > 0.0);
        Self {
            n,
            band,
            candidates: pool,
            weights,
            count,
            take_all: false,
        }
    }

    /// `_generate_cartesian_line_mask`: an even truncated band, `int(n / R)` lines in all, the
    /// rest drawn from `(1 - |linspace|)^decay_power` (every outer line when the budget covers them).
    pub fn cartesian_lines(
        n: usize,
        center_fraction: f64,
        acceleration: f64,
        decay_power: f64,
    ) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncEven);
        let k = (n as f64 * center_fraction) as i64;
        let k = k + k % 2;
        let start = (n as i64 - k).div_euclid(2);
        let pool: Vec<i64> = (0..start.max(0)).chain(start + k..n as i64).collect();
        let remaining = ((n as f64 / acceleration) as i64 - k).max(0) as usize;
        let w: Vec<f64> = linspace_pm1(n)
            .iter()
            .map(|&x| npow(1.0 - x.abs(), decay_power))
            .collect();
        let take_all = remaining >= pool.len();
        let mut plan = Self::build(n, band, pool, Some(&w), 0);
        let selectable = plan.weights.as_ref().map_or(plan.candidates.len(), |v| {
            v.iter().filter(|&&x| x > 0.0).count()
        });
        plan.count = remaining.min(selectable);
        plan.take_all = take_all;
        plan
    }

    /// `_generate_equispaced`: the truncated band plus every `max(1, round(R))`-th line. No draw.
    pub fn equispaced(n: usize, center_fraction: f64, acceleration: f64) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncFromEdge);
        Self::lattice(n, band, acceleration)
    }

    /// The loader's `equispaced`: the lattice of [`LinePlan::equispaced`] around the band of
    /// [`LinePlan::loader`]. No draw.
    pub fn loader_equispaced(n: usize, center_fraction: f64, acceleration: f64) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncSymmetric);
        Self::lattice(n, band, acceleration)
    }

    /// `band` plus the lines `0, s, 2 s, ...` of the whole axis, `s = max(1, round(R))`: the phase
    /// does not restart at the band, so both sides of it lie on one lattice.
    fn lattice(n: usize, band: Range<usize>, acceleration: f64) -> Self {
        let step = py_round(acceleration).max(1) as usize;
        let grid = (0..n as i64).step_by(step).collect();
        Self {
            n,
            band,
            candidates: grid,
            weights: None,
            count: 0,
            take_all: true,
        }
    }

    /// `_generate_gaussian`: the truncated band plus `int(n / R) - band` lines drawn from the
    /// Gaussian of `std_scale`.
    pub fn gaussian(n: usize, center_fraction: f64, acceleration: f64, std_scale: f64) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncFromEdge);
        let k = (n as f64 * center_fraction) as i64;
        let pool = outside(n, &band);
        let remaining = ((n as f64 / acceleration) as i64 - k).max(0) as usize;
        let count = remaining.min(pool.len());
        Self::build(n, band, pool, Some(&gaussian_weights(n, std_scale)), count)
    }

    /// `_generate_random`'s budget: the truncated band plus `int(n / R) - band` outer lines
    /// (the min-gap greedy pass and its uniform top-up are [`random_gap_lines`]).
    pub fn random(n: usize, center_fraction: f64, acceleration: f64) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncFromEdge);
        let k = (n as f64 * center_fraction) as i64;
        let pool = outside(n, &band);
        let remaining = ((n as f64 / acceleration) as i64 - k).max(0) as usize;
        Self::build(n, band, pool, None, remaining)
    }

    /// `_generate_variable_density`: the band `[n//2 - k//2, +k)`, `k = int(n cf)`, plus
    /// `int(n / R) - k` lines drawn from `get_variable_density_pdf(n, power)`.
    pub fn variable_density(n: usize, center_fraction: f64, acceleration: f64, power: f64) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncOnDc);
        let k = (n as f64 * center_fraction) as i64;
        let pool = outside(n, &band);
        let needed = ((n as f64 / acceleration) as i64 - k).max(0) as usize;
        let count = needed.min(pool.len());
        Self::build(
            n,
            band,
            pool,
            Some(&variable_density_weights(n, power)),
            count,
        )
    }

    /// `PhysicsInformedMasking`: the band `[n//2 - k//2, n//2 + k//2)`, `k = int(n cf)`, plus
    /// `int(outer / R)` outer lines, uniform or (`density_power`) from the float32 PDF
    /// clamped at the smallest normal float32, as the loader's `variable_density_1d`.
    pub fn loader(
        n: usize,
        center_fraction: f64,
        acceleration: f64,
        density_power: Option<f64>,
    ) -> Self {
        let band = acs_lines(n, center_fraction, AcsRule::TruncSymmetric);
        let pool = outside(n, &band);
        let count = if pool.is_empty() || acceleration <= 0.0 {
            0
        } else {
            (pool.len() as f64 / acceleration) as usize
        };
        let w = density_power.map(|p| {
            let raw = variable_density_weights(n, p);
            let sum: f64 = raw.iter().sum();
            raw.iter()
                .map(|&v| f64::from(((v / sum) as f32).max(f32::MIN_POSITIVE)))
                .collect::<Vec<_>>()
        });
        Self::build(n, band, pool, w.as_deref(), count)
    }

    /// `peripheral` (`_generate_cartesian_peripheral`): every `max(1, round(R))`-th line outside
    /// the centred band of `max(1, round(n skip))` lines; the band itself is NOT sampled.
    pub fn peripheral(n: usize, skip_fraction: f64, acceleration: f64) -> Self {
        let skip = acs_lines(n, skip_fraction, AcsRule::RoundFromEdge { min: 1 });
        let step = py_round(acceleration).max(1) as usize;
        let grid = outside(n, &skip).into_iter().step_by(step).collect();
        Self {
            n,
            band: 0..0,
            candidates: grid,
            weights: None,
            count: 0,
            take_all: true,
        }
    }

    /// The `(n,)` line mask: the band, then every candidate when `take_all`, else
    /// `candidates[chosen]` (`chosen` indexes the candidates, the owner's draw order).
    pub fn lines_into(&self, chosen: &[i64], out: &mut [u8]) -> Result<()> {
        if out.len() != self.n {
            return Err(Error::Value(format!(
                "{} lines for a plan of {}",
                out.len(),
                self.n
            )));
        }
        out[self.band.clone()].fill(1);
        if self.take_all {
            self.candidates.iter().for_each(|&l| out[l as usize] = 1);
            return Ok(());
        }
        for &c in chosen {
            let l = usize::try_from(c)
                .ok()
                .and_then(|c| self.candidates.get(c))
                .ok_or_else(|| {
                    Error::Index(format!("candidate {c} of {}", self.candidates.len()))
                })?;
            out[*l as usize] = 1;
        }
        Ok(())
    }

    /// The band plus the given `lines` (line numbers, not candidate positions); every
    /// candidate when `take_all`, where the owner draws nothing.
    pub fn lines_with(&self, lines: &[i64], out: &mut [u8]) -> Result<()> {
        if self.take_all {
            return self.lines_into(&[], out);
        }
        if out.len() != self.n {
            return Err(Error::Value(format!(
                "{} lines for a plan of {}",
                out.len(),
                self.n
            )));
        }
        out[self.band.clone()].fill(1);
        for &l in lines {
            let l = usize::try_from(l).ok().filter(|&l| l < self.n);
            out[l.ok_or_else(|| Error::Index(format!("line outside 0..{}", self.n)))?] = 1;
        }
        Ok(())
    }
}
