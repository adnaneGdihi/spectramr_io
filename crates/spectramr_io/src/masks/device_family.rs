//! What the device kernels read of a scheduled [`Family`]: its kind code, scalars, the two
//! per-timestep tables and the draw-independent unit table. Every value is resolved by the host
//! owner (`Scheduled::at`, `Family::table`), so the kernels hold no second copy of the schedule.

use super::super::core::error::{Error, Result};
use super::family::Family;
use super::learned::Pattern;
use super::lines::check_pf_fraction;
use super::timestep::Scheduled;
use std::sync::Arc;

/// Kind codes: the `FK_*` defines of `backend/cuda/masks/family.cu`, which a test cross-checks.
#[rustfmt::skip]
pub const KINDS: [(&str, u32); 16] = [
    ("RANDOM", 0), ("LINEAR", 1), ("NESTED", 2), ("UNIFORM", 3), ("VD1D", 4), ("VD2D", 5),
    ("VD", 6), ("DNESTED", 7), ("DNESTED_LINES", 8), ("CAVA", 9), ("PF", 10), ("LOWPASS", 11),
    ("LEARNED", 12), ("TRAJ", 13), ("MULTI", 14), ("POISSON", 15),
];

pub fn kind_code(name: &str) -> u32 {
    KINDS.iter().find(|k| k.0 == name).map_or(u32::MAX, |k| k.1)
}

/// A scheduled family as the device reads it.
#[derive(Clone, Debug)]
pub struct DeviceFamily {
    pub kind: u32,
    /// Lines run along rows (the owners' `line_axis="y"`); 0 for a family without lines.
    pub rows: bool,
    /// `[core_fraction, center_fraction, pf_fraction]`, 0 where a family has none.
    pub scalars: [f64; 3],
    /// `fraction(t)` and the current ACS fraction at `t` (0 where a family has none), per step.
    pub fraction: Vec<f64>,
    pub center: Vec<f64>,
    /// `Family::table`: weights per line or bin; empty when the family draws none.
    pub table: Vec<f64>,
    pub pattern: Option<Arc<Pattern>>,
}

/// `(kind, rows, scalars)` of `f` before its schedule is applied.
fn shape(f: &Family) -> (&'static str, bool, [f64; 3]) {
    match *f {
        Family::RandomCartesian { core_fraction, .. } => {
            ("RANDOM", false, [core_fraction, 0.0, 0.0])
        }
        Family::Linear { core_fraction, .. } => ("LINEAR", false, [core_fraction, 0.0, 0.0]),
        Family::Nested { core_fraction, .. } => ("NESTED", false, [core_fraction, 0.0, 0.0]),
        Family::UniformCartesian { rows, .. } => ("UNIFORM", rows, [0.0; 3]),
        Family::VdCartesian1d {
            rows,
            center_fraction,
            ..
        } => ("VD1D", rows, [0.0, center_fraction, 0.0]),
        Family::Vd2dGaussian { core_fraction, .. } => ("VD2D", false, [core_fraction, 0.0, 0.0]),
        Family::VariableDensity { core_fraction, .. } => ("VD", false, [core_fraction, 0.0, 0.0]),
        Family::DensityNested {
            line_rows,
            core_fraction,
            ..
        } => match line_rows {
            None => ("DNESTED", false, [core_fraction, 0.0, 0.0]),
            Some(rows) => ("DNESTED_LINES", rows, [core_fraction, 0.0, 0.0]),
        },
        Family::Cava {
            center_fraction, ..
        } => ("CAVA", false, [0.0, center_fraction, 0.0]),
        Family::PartialFourier {
            rows,
            pf_fraction,
            center_fraction,
        } => ("PF", rows, [0.0, center_fraction, pf_fraction]),
        Family::LowPass { .. } => ("LOWPASS", false, [0.0; 3]),
        Family::LearnedPattern { .. } => ("LEARNED", false, [0.0; 3]),
        Family::Trajectory { .. } => ("TRAJ", false, [0.0; 3]),
        Family::PoissonDisk {
            center_fraction,
            min_radius,
            max_density,
            ..
        } => (
            "POISSON",
            false,
            [max_density, center_fraction, min_radius as f64],
        ),
        Family::MultiMask { .. } => ("MULTI", false, [0.0; 3]),
    }
}

/// `(fraction, current center)` of `f` at one timestep.
fn at_step(f: &Family) -> (f64, f64) {
    match *f {
        Family::RandomCartesian { fraction, .. }
        | Family::Linear { fraction, .. }
        | Family::Nested { fraction, .. }
        | Family::Vd2dGaussian { fraction, .. }
        | Family::VariableDensity { fraction, .. }
        | Family::DensityNested { fraction, .. }
        | Family::Cava { fraction, .. }
        | Family::Trajectory { fraction, .. }
        | Family::PoissonDisk { fraction, .. }
        | Family::LowPass { fraction } => (fraction, 0.0),
        Family::UniformCartesian {
            center_fraction,
            fraction,
            ..
        }
        | Family::MultiMask {
            center_fraction,
            fraction,
            ..
        } => (fraction, center_fraction),
        Family::VdCartesian1d {
            current_center_fraction,
            fraction,
            ..
        } => (fraction, current_center_fraction),
        Family::PartialFourier { .. } | Family::LearnedPattern { .. } => (0.0, 0.0),
    }
}

impl Scheduled {
    /// The device description on an `(h, w)` plane; raises what the host raises before any draw.
    pub fn device_family(&self, h: usize, w: usize) -> Result<DeviceFamily> {
        let (name, rows, scalars) = shape(&self.family);
        if let Family::PartialFourier { pf_fraction, .. } = self.family {
            check_pf_fraction(pf_fraction)?;
        }
        if h == 0 || w == 0 {
            return Err(Error::Value(format!("a {h}x{w} plane has no bins")));
        }
        let steps: Vec<(f64, f64)> = (0..self.schedule.num_timesteps as i64)
            .map(|t| self.at(t).map(|f| at_step(&f)))
            .collect::<Result<_>>()?;
        let pattern = match &self.family {
            Family::LearnedPattern { pattern } => Some(pattern.clone()),
            _ => None,
        };
        let fraction: Vec<f64> = steps.iter().map(|s| s.0).collect();
        // A trajectory's `center` column is the prefix length per step and its table the first
        // hit per bin, both resolved here by the host owner.
        let (table, center) = match self.at(0)? {
            Family::Trajectory {
                sweep,
                core_fraction,
                ..
            } => sweep.device_columns(core_fraction, (h, w), &fraction)?,
            _ => (
                self.family.table(h, w)?,
                steps.iter().map(|s| s.1).collect(),
            ),
        };
        Ok(DeviceFamily {
            kind: kind_code(name),
            rows,
            scalars,
            fraction,
            center,
            table,
            pattern,
        })
    }
}
