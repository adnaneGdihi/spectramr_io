//! The acceleration ladder of the cold-diffusion cascade: `timestep -> R(t) -> sampled fraction`,
//! and the ACS width that shrinks along it (`sampling/schedule.py`, `sampling/center_floor.py`).
//!
//! Equivalence: every value is the owner's float64 formula in the owner's operation order, so a
//! schedule is bitwise the owner's where libm's `exp` and `pow` agree (they are the same
//! libm calls). The owner clamps an out-of-range timestep silently in the accelerator and raises
//! in `KSpaceMaskGenerator.generate_acceleration_mask`; every production path goes through the
//! second, so this raises too.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, named};

/// Rate constant of the `exponential` ramp, shared with `severity.py`.
const EXPONENTIAL_RATE: f64 = 5.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Linear,
    Polynomial,
    PowerLaw,
    Exponential,
    Step,
}

pub const KINDS: [(&str, Kind); 5] = [
    ("linear", Kind::Linear),
    ("polynomial", Kind::Polynomial),
    ("power_law", Kind::PowerLaw),
    ("exponential", Kind::Exponential),
    ("step", Kind::Step),
];

/// One resolved ladder (`base`, `max` already clamped to at least 1 as the owner's constructor does).
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    pub kind: Kind,
    pub num_timesteps: usize,
    pub base: f64,
    pub max: f64,
    pub power: f64,
    /// `acceleration_range` when the arm declared it; the `step` ladder reads it.
    pub range: Option<Vec<f64>>,
    /// The ACS floor at the highest acceleration; `None` keeps the ACS at its nominal width.
    pub min_center_fraction: Option<f64>,
}

impl Schedule {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: &str,
        num_timesteps: usize,
        base: f64,
        max: f64,
        power: f64,
        range: Option<Vec<f64>>,
        min_center_fraction: Option<f64>,
    ) -> Result<Self> {
        let kind = named(&KINDS, kind).ok_or_else(|| {
            let mut names: Vec<&str> = KINDS.iter().map(|k| k.0).collect();
            names.sort_unstable();
            Error::Value(format!(
                "unknown acceleration_schedule {kind:?}. Supported: {}.",
                List::Plain.render(&names)
            ))
        })?;
        if num_timesteps == 0 {
            return Err(Error::Value(
                "num_timesteps must be a positive integer".into(),
            ));
        }
        let max = max.max(1.0);
        if let Some(floor) = min_center_fraction {
            let budget = 1.0 / max;
            if floor > budget {
                return Err(Error::Value(format!(
                    "min_center_fraction ({floor:.4}) exceeds the sampling budget at \
                     max_acceleration={max} ({budget:.4} of k-space); the declared floor is \
                     unreachable"
                )));
            }
        }
        Ok(Self {
            kind,
            num_timesteps,
            base: base.max(1.0),
            max,
            power,
            range: range.filter(|r| !r.is_empty()),
            min_center_fraction,
        })
    }

    fn check(&self, t: i64) -> Result<usize> {
        usize::try_from(t)
            .ok()
            .filter(|&u| u < self.num_timesteps)
            .ok_or_else(|| {
                Error::Value(format!(
                    "timestep {t} is outside the schedule [0, {})",
                    self.num_timesteps
                ))
            })
    }

    /// `_normalized_progress`: `t / (T - 1)` shaped by the ladder; 1 for a single-step horizon.
    pub fn progress(&self, t: i64) -> Result<f64> {
        let t = self.check(t)?;
        if self.num_timesteps <= 1 {
            return Ok(1.0);
        }
        let ratio = t as f64 / (self.num_timesteps - 1) as f64;
        Ok(match self.kind {
            Kind::Linear | Kind::Step => ratio,
            Kind::PowerLaw | Kind::Polynomial => ratio.powf(self.power),
            Kind::Exponential => {
                ((ratio * EXPONENTIAL_RATE).exp() - 1.0) / (EXPONENTIAL_RATE.exp() - 1.0)
            }
        })
    }

    /// `get_acceleration_factor`: `base` at `t = 0` up to `max` at `t = T - 1`.
    pub fn factor(&self, t: i64) -> Result<f64> {
        let ratio = self.progress(t)?;
        if self.kind == Kind::Step {
            return Ok(match &self.range {
                Some(r) => r[((ratio * r.len() as f64) as usize).min(r.len() - 1)],
                None if ratio < 0.5 => self.base,
                None => self.max,
            });
        }
        let span = (self.max - self.base).max(0.0);
        Ok(self.base + ratio * span)
    }

    /// `_target_sampling_fraction`: `1 / max(1, R(t))`.
    pub fn fraction(&self, t: i64) -> Result<f64> {
        Ok(1.0 / self.factor(t)?.max(1.0))
    }

    /// `_current_center_fraction`: the ACS at `t`, shrinking toward the declared floor. The owner
    /// applies `power` a second time on top of the ladder's own, and so does this.
    pub fn center(&self, t: i64, center_fraction: f64) -> Result<f64> {
        let t_ok = self.progress(t)?;
        Ok(match self.min_center_fraction {
            Some(floor) if floor < center_fraction => {
                center_fraction - t_ok.powf(self.power) * (center_fraction - floor)
            }
            _ => center_fraction,
        })
    }
}
