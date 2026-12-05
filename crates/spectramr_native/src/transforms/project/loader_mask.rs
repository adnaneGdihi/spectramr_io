//! `PhysicsInformedMasking`'s mask (`data/transforms/tio_physics.py:72`, `_generate_mask`): the
//! truncated centred band of `int(n cf)` lines plus the outer pattern, on the `(n1, n2)` plane of
//! a `(C, n1, n2, D)` k-space, lines indexing axis 1 (`line_axis` `y`) or axis 2 (`x`).
//!
//! - `random_cartesian`: `int(outer / R)` outer lines, a uniform permutation prefix (all of them
//!   when the budget covers them, as `randperm(n)[:k]`);
//! - `variable_density_1d`: the same count from the float32 density-2 PDF without replacement
//!   (`masks::line_sets::LinePlan::loader`); a budget above the pool raises torch's message;
//! - `sle_kappa`: the band plus exactly `int(outer / R) * n2` SLE bins outside it
//!   ([`super::mask_gen::sle_budget`]).
//!
//! Draws come from a Philox stream of seed `line_mask_seed + n_lines`, fixed per shape as the
//! owner's torch generator of that seed, so the outer geometry matches in distribution only. One
//! [`LoaderMask`] is shared by every call of one transform and caches each shape's mask, as the
//! owner's `_mask_cache` (the SLE mask costs `O(shots * steps^2)`).

use super::super::super::core::error::{Error, Result};
use super::super::super::masks::line_sets::LinePlan;
use super::super::super::masks::rules::{AcsRule, acs_lines, set_line};
use super::super::super::rng::Stream;
use super::mask_gen::sle_budget;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pattern {
    Uniform,
    Density,
    Sle,
}

impl Pattern {
    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "random_cartesian",
            Self::Density => "variable_density_1d",
            Self::Sle => "sle_kappa",
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "random_cartesian" => Ok(Self::Uniform),
            "variable_density_1d" => Ok(Self::Density),
            "sle_kappa" => Ok(Self::Sle),
            other => Err(Error::Value(format!(
                "loader sampling pattern {other:?}; expected one of ['random_cartesian', \
                 'variable_density_1d', 'sle_kappa']"
            ))),
        }
    }
}

/// One shape's mask: `(n1 * n2)` float32 0/1, the realised acceleration, the SLE shots.
pub struct Built {
    pub mask: Vec<f32>,
    pub realised: f64,
    pub shots: usize,
}

/// One built mask per `(n1, n2)`.
type Cache = HashMap<(usize, usize), Arc<Built>>;

pub struct LoaderMask {
    pub acceleration: f64,
    pub center_fraction: f64,
    /// `line_axis == "y"`: lines index axis 1.
    pub rows: bool,
    pub pattern: Pattern,
    pub seed: u64,
    cache: Mutex<Cache>,
}

impl LoaderMask {
    pub fn new(acceleration: f64, cf: f64, rows: bool, pattern: Pattern, seed: u64) -> Self {
        Self {
            acceleration,
            center_fraction: cf,
            rows,
            pattern,
            seed,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// The `(n1, n2)` mask, built once per shape.
    pub fn get(&self, n1: usize, n2: usize) -> Result<Arc<Built>> {
        if let Some(b) = self.lock()?.get(&(n1, n2)) {
            return Ok(b.clone());
        }
        let built = Arc::new(self.build(n1, n2)?);
        self.lock()?.insert((n1, n2), built.clone());
        Ok(built)
    }

    /// `{(n1, n2): shots}` of the SLE masks built so far.
    pub fn shots(&self) -> Result<Vec<((usize, usize), usize)>> {
        let mut v: Vec<_> = self.lock()?.iter().map(|(k, b)| (*k, b.shots)).collect();
        v.sort();
        Ok(v)
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Cache>> {
        self.cache
            .lock()
            .map_err(|_| Error::Runtime("the loader mask cache was poisoned".into()))
    }

    /// `_expand_lines` of the 0/1 lines over `(n1, n2)`.
    fn expand(&self, lines: &[u8], n1: usize, n2: usize) -> Vec<u8> {
        let mut m = vec![0u8; n1 * n2];
        for (l, _) in lines.iter().enumerate().filter(|(_, v)| **v != 0) {
            set_line(&mut m, n1, n2, self.rows, l, 1);
        }
        m
    }

    fn build(&self, n1: usize, n2: usize) -> Result<Built> {
        let (n, other) = if self.rows { (n1, n2) } else { (n2, n1) };
        let r = self.acceleration;
        let s = Stream::from_seed(self.seed.wrapping_add(n as u64));
        let (mask, shots) = match self.pattern {
            Pattern::Uniform | Pattern::Density => {
                let density = (self.pattern == Pattern::Density).then_some(2.0);
                let mut p = LinePlan::loader(n, self.center_fraction, r, density);
                if p.count > p.candidates.len() {
                    if density.is_some() {
                        return Err(Error::Runtime(
                            "cannot sample n_sample > prob_dist.size(-1) samples without \
                             replacement"
                                .into(),
                        ));
                    }
                    p.count = p.candidates.len();
                }
                let mut lines = vec![0u8; n];
                p.lines_into(&p.draw(&s, 0)?, &mut lines)?;
                (self.expand(&lines, n1, n2), 0)
            }
            Pattern::Sle => {
                let band = acs_lines(n, self.center_fraction, AcsRule::TruncSymmetric);
                let mut lines = vec![0u8; n];
                band.clone().for_each(|l| lines[l] = 1);
                let acs = self.expand(&lines, n1, n2);
                let outer = n - band.len();
                let budget = if r > 0.0 {
                    (outer as f64 / r) as usize
                } else {
                    0
                };
                let allowed: Vec<u8> = acs.iter().map(|&v| u8::from(v == 0)).collect();
                let (sle, shots) = sle_budget(n1, n2, budget * other, Some(&allowed), &s)?;
                let m = acs.iter().zip(&sle).map(|(&a, &b)| a | b).collect();
                (m, shots)
            }
        };
        let sum: f64 = mask.iter().map(|&v| f64::from(v)).sum();
        Ok(Built {
            realised: n as f64 / (sum / other as f64).max(1.0),
            mask: mask.into_iter().map(f32::from).collect(),
            shots,
        })
    }
}
