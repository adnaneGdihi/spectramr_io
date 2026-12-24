//! The accelerator registry of the Rust side: one [`Family`] per `_ACCELERATOR_REGISTRY` pattern
//! with its resolved parameters, the draws it consumes ([`Draws`]) and where they come from.
//!
//! A mask is `mask_into(draws)`: bitwise the owner's for the owner's draws. [`Family::draw`]
//! makes those draws from a `rng::Stream` instead, equal to the owner's in distribution only:
//! permutations are `Stream::permutation_into`, weighted orders (torch `multinomial`, the Gumbel
//! top-k) `Stream::sample_weighted_into`, uniform scores `fill_uniform_f32`. Draw `index` reads
//! permutation and weighted sub-streams `4 index + slot` and uniforms from `index * 2^32`, so it is
//! a pure function of `(seed, index)`: the same index at another timestep gives the same ranking
//! and the owners' nesting `M_{t+1} ⊆ M_t` holds.

use super::super::core::error::Result;
use super::learned::Pattern;
use super::lines::{density_nested, partial_fourier, uniform_cartesian, vd_cartesian_1d};
use super::points::{cava, linear, nested, random_cartesian, variable_density, vd_2d_gaussian};
use super::poisson_disk;
use super::rules::center_patch;
use super::traj_family::Sweep;
use std::sync::Arc;

/// The geometry a mask family name selects; `GEOMETRIES` is the one name table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    RandomCartesian,
    Linear,
    Nested,
    UniformCartesian,
    VdCartesian1d,
    Vd2dGaussian,
    VariableDensity,
    DensityNested,
    Cava,
    PartialFourier,
    LowPass,
    LearnedPattern,
    /// `radial` and `golden_angle`: the owner serves both names from one class.
    Radial,
    Spiral,
    PoissonDisk,
    MultiMask,
}

#[rustfmt::skip]
pub const GEOMETRIES: [(&str, Geometry); 18] = [
    ("random_cartesian", Geometry::RandomCartesian),
    ("linear", Geometry::Linear),
    ("nested", Geometry::Nested),
    ("uniform_cartesian", Geometry::UniformCartesian),
    ("equispaced", Geometry::UniformCartesian),
    ("variable_density_1d", Geometry::VdCartesian1d),
    ("variable_density_2d_gaussian", Geometry::Vd2dGaussian),
    ("variable_density", Geometry::VariableDensity),
    ("density_nested", Geometry::DensityNested),
    ("variable_density_cava", Geometry::Cava),
    ("partial_fourier", Geometry::PartialFourier),
    ("low_pass", Geometry::LowPass),
    ("learned_pattern", Geometry::LearnedPattern),
    ("radial", Geometry::Radial),
    ("golden_angle", Geometry::Radial),
    ("spiral", Geometry::Spiral),
    ("poisson_disk", Geometry::PoissonDisk),
    ("multi_mask", Geometry::MultiMask),
];

/// A pattern with the parameters its geometry reads (the schedule already resolved).
#[derive(Clone, Debug, PartialEq)]
pub enum Family {
    RandomCartesian {
        core_fraction: f64,
        fraction: f64,
    },
    Linear {
        core_fraction: f64,
        fraction: f64,
    },
    Nested {
        core_fraction: f64,
        fraction: f64,
    },
    UniformCartesian {
        rows: bool,
        center_fraction: f64,
        fraction: f64,
    },
    VdCartesian1d {
        rows: bool,
        center_fraction: f64,
        current_center_fraction: f64,
        fraction: f64,
        density_power: f64,
    },
    Vd2dGaussian {
        core_fraction: f64,
        fraction: f64,
        sigma_scaling: f64,
    },
    VariableDensity {
        core_fraction: f64,
        fraction: f64,
        density_power: f64,
    },
    DensityNested {
        line_rows: Option<bool>,
        core_fraction: f64,
        fraction: f64,
        density_power: f64,
    },
    Cava {
        center_fraction: f64,
        fraction: f64,
    },
    PartialFourier {
        rows: bool,
        pf_fraction: f64,
        center_fraction: f64,
    },
    LowPass {
        fraction: f64,
    },
    /// The loaded `pattern_path` (`learned.rs`); there is no fallback.
    LearnedPattern {
        pattern: Arc<Pattern>,
    },
    /// A golden-angle prefix plus a fixed ACS core (`traj_family.rs`). `core_fraction` is the
    /// clamped `center_fraction` until `Scheduled::at` caps it by the ladder.
    Trajectory {
        sweep: Sweep,
        core_fraction: f64,
        fraction: f64,
    },
    PoissonDisk {
        center_fraction: f64,
        fraction: f64,
        min_radius: usize,
        max_density: f64,
    },
    /// `uniform_cartesian` along `y` at even timesteps and `x` at odd ones; `rows` is resolved
    /// by `Scheduled::at`.
    MultiMask {
        rows: bool,
        center_fraction: f64,
        fraction: f64,
    },
}

/// The owner's random draws a family consumes; empty when unused.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Draws {
    /// A full ranking (`argsort`, Gumbel top-k, `multinomial`) of bins or lines.
    pub ranking: Vec<i64>,
    /// A `randperm` the family indexes its free bins or lines with.
    pub perm: Vec<i64>,
    /// `_ensure_sample_budget`'s `randperm` of the lines or bins.
    pub budget: Vec<i64>,
}

impl Family {
    /// The family's mask on one `(h, w)` plane for the given draws (bitwise the owner's).
    pub fn mask_into(&self, h: usize, w: usize, d: &Draws, out: &mut [u8]) -> Result<()> {
        out.fill(0);
        match self.clone() {
            Family::RandomCartesian { fraction, .. } => {
                random_cartesian(h, w, fraction, &d.ranking, out)
            }
            Family::Linear {
                core_fraction,
                fraction,
            } => linear(h, w, core_fraction, fraction, &d.perm, out),
            Family::Nested {
                core_fraction,
                fraction,
            } => nested(h, w, core_fraction, fraction, &d.perm, out),
            Family::UniformCartesian {
                rows,
                center_fraction,
                fraction,
            }
            | Family::MultiMask {
                rows,
                center_fraction,
                fraction,
            } => uniform_cartesian(
                h,
                w,
                rows,
                center_fraction,
                fraction,
                &d.perm,
                &d.budget,
                out,
            ),
            Family::VdCartesian1d {
                rows,
                center_fraction,
                current_center_fraction,
                fraction,
                ..
            } => vd_cartesian_1d(
                h,
                w,
                rows,
                center_fraction,
                current_center_fraction,
                fraction,
                &d.ranking,
                &d.budget,
                out,
            ),
            Family::Vd2dGaussian {
                core_fraction,
                fraction,
                ..
            } => vd_2d_gaussian(h, w, core_fraction, fraction, &d.ranking, &d.budget, out),
            Family::VariableDensity {
                core_fraction,
                fraction,
                ..
            } => variable_density(h, w, core_fraction, fraction, &d.ranking, out),
            Family::DensityNested {
                line_rows,
                core_fraction,
                fraction,
                ..
            } => density_nested(h, w, line_rows, core_fraction, fraction, &d.ranking, out),
            Family::Cava {
                center_fraction,
                fraction,
            } => cava(h, w, center_fraction, fraction, &d.ranking, &d.budget, out),
            Family::PartialFourier {
                rows,
                pf_fraction,
                center_fraction,
            } => partial_fourier(h, w, rows, pf_fraction, center_fraction, out),
            Family::LowPass { fraction } => center_patch(out, h, w, fraction).map(|_| ()),
            Family::LearnedPattern { pattern } => pattern.mask_into(h, w, out),
            Family::Trajectory {
                sweep,
                core_fraction,
                fraction,
            } => sweep.mask_into((h, w), core_fraction, fraction, &d.ranking, out),
            Family::PoissonDisk {
                center_fraction,
                fraction,
                ..
            } => poisson_disk::mask(
                (h, w),
                (center_fraction, fraction),
                (&d.ranking, &d.budget),
                out,
            ),
        }
    }
}
