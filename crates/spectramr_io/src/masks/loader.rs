//! The line mask of `PhysicsInformedMasking` (`data/transforms/tio_physics.py:72`,
//! `_generate_mask`): the truncated centred band of `int(n cf)` lines plus the outer pattern, on
//! the `(n1, n2)` plane of a `(C, n1, n2, D)` k-space, lines indexing axis 1 (`line_axis` `y`) or
//! axis 2 (`x`).
//!
//! - `random_cartesian`: `int(outer / R)` outer lines, a uniform permutation prefix (all of them
//!   when the budget covers them, as `randperm(n)[:k]`);
//! - `variable_density_1d`: the same count from the float32 density-2 PDF without replacement
//!   (`line_sets::LinePlan::loader`); a budget above the pool raises torch's message;
//! - `sle_kappa`: the band plus exactly `int(outer / R) * n2` SLE bins outside it
//!   ([`sle::loader_mask`]);
//! - `equispaced`: the band plus every `R`-th line from line 0 (`LinePlan::loader_equispaced`),
//!   `R` an integer. No draw. Its stage keeps only the lines the item acquired
//!   (`transforms::project::loader_mask`), so here the whole axis counts as acquired.
//!
//! Draws come from a Philox stream of seed `seed + n_lines`, fixed per shape as the owner's torch
//! generator of that seed, so the outer geometry matches in distribution only.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::rng::Stream;
use super::line_sets::LinePlan;
use super::rules::expand_lines;
use super::sle;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pattern {
    Uniform,
    Density,
    Sle,
    Equispaced,
}

impl Pattern {
    /// The owner's sampling-pattern names, in its order.
    pub const NAMES: [&'static str; 4] = [
        "random_cartesian",
        "variable_density_1d",
        "sle_kappa",
        "equispaced",
    ];
    const ALL: [Pattern; 4] = [Self::Uniform, Self::Density, Self::Sle, Self::Equispaced];

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    const TABLE: Names<Pattern> = Names::parallel(
        &Self::NAMES,
        &Self::ALL,
        "loader sampling pattern {name:?}; expected one of {legal}",
        List::Brackets,
    );

    pub fn parse(name: &str) -> Result<Self> {
        Ok(Self::TABLE.parse(name)?)
    }

    /// Whether the mask is cut to the lines each item acquired, so it differs between items of
    /// one shape.
    pub fn follows_acquired_lines(self) -> bool {
        self == Self::Equispaced
    }

    /// Refuses an acceleration the pattern cannot draw: a lattice step is a whole number.
    pub fn check_acceleration(self, r: f64) -> Result<()> {
        if self == Self::Equispaced && !(r >= 1.0 && r.is_finite() && r.fract() == 0.0) {
            return Err(Error::Value(format!(
                "sampling pattern 'equispaced' keeps every R-th line and needs an integer \
                 base_acceleration >= 1, got {r}"
            )));
        }
        Ok(())
    }
}

/// The `(n1 * n2)` 0/1 mask of `pattern` and its SLE shots (0 for the line patterns).
pub fn plane(
    pattern: Pattern,
    (n1, n2): (usize, usize),
    rows: bool,
    center_fraction: f64,
    r: f64,
    seed: u64,
) -> Result<(Vec<u8>, usize)> {
    let n = if rows { n1 } else { n2 };
    let s = Stream::from_owner_seed(seed.wrapping_add(n as u64));
    match pattern {
        Pattern::Uniform | Pattern::Density => {
            let density = (pattern == Pattern::Density).then_some(2.0);
            let mut p = LinePlan::loader(n, center_fraction, r, density);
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
            Ok((expand_lines(&lines, n1, n2, rows), 0))
        }
        Pattern::Equispaced => {
            pattern.check_acceleration(r)?;
            let mut lines = vec![0u8; n];
            LinePlan::loader_equispaced(n, center_fraction, r).lines_into(&[], &mut lines)?;
            Ok((expand_lines(&lines, n1, n2, rows), 0))
        }
        Pattern::Sle => sle::loader_mask(n1, n2, rows, center_fraction, r, &s),
    }
}
