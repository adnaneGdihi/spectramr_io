//! The one trajectory request: the NUFFT trajectories of `trajectories.py` and the cold-diffusion
//! orderings of `trajectory_ladder.py` are the same coordinates (`traj.rs`), so one `Spec` builds
//! both. What differs is the dialect the request is read in (`names.rs`): kinds, defaults and
//! which keys are allowed.

use super::super::core::error::{Error, Result};
use super::traj::{self, Trajectory};

/// More samples than this is refused rather than allocated.
pub const MAX_SAMPLES: usize = 1 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajKind {
    Radial,
    GoldenAngle,
    Spiral,
    Epi,
    GoldenRadial,
    GoldenSpiral,
}

/// The ordering dialect (`trajectory_bins`, the repetition `M1`).
pub const ORDERING: [(&str, TrajKind); 4] = [
    ("radial", TrajKind::Radial),
    ("spiral", TrajKind::Spiral),
    ("golden_radial", TrajKind::GoldenRadial),
    ("golden_spiral", TrajKind::GoldenSpiral),
];

/// The NUFFT dialect (`get_trajectory`).
pub const NUFFT: [(&str, TrajKind); 4] = [
    ("radial", TrajKind::Radial),
    ("golden_angle", TrajKind::GoldenAngle),
    ("spiral", TrajKind::Spiral),
    ("epi", TrajKind::Epi),
];

/// One parsed trajectory request.
#[derive(Clone, Debug, PartialEq)]
pub enum Spec {
    Radial {
        per: usize,
        spokes: usize,
        golden: bool,
    },
    Spiral {
        arms: usize,
        turns: f64,
        per: usize,
        golden: bool,
    },
    Epi {
        h: usize,
        w: usize,
        accel: usize,
    },
    GoldenRadial {
        h: usize,
        w: usize,
    },
    GoldenSpiral {
        h: usize,
        w: usize,
        turns: f64,
        per: usize,
    },
}

fn bad(msg: String) -> Error {
    Error::Value(msg)
}

impl Spec {
    /// The NUFFT dialect's limits on a request; an out-of-range field raises.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Spec::Radial { per, spokes, .. } if spokes < 1 || per < 1 => Err(bad(format!(
                "num_spokes and samples_per_spoke must be >= 1, got {spokes}, {per}"
            ))),
            Spec::Spiral {
                arms, turns, per, ..
            } if arms < 1 || per < 2 || !turns.is_finite() => Err(bad(format!(
                "spiral needs num_arms >= 1, samples_per_arm >= 2 and finite \
                 num_turns, got {arms}, {per}, {turns}"
            ))),
            Spec::Epi { h, accel, .. } if accel < 1 || h / accel == 0 => Err(bad(format!(
                "acceleration must be in 1..={h} (lines = floor(H / acceleration)), got {accel}"
            ))),
            _ => Ok(()),
        }
    }

    /// The samples `N` of the trajectory.
    pub fn samples(&self) -> Result<usize> {
        let (a, b) = match *self {
            Spec::Radial { per, spokes, .. } => (per, spokes),
            Spec::Spiral { arms, per, .. } => (per, arms),
            Spec::Epi { h, w, accel } => (w, h / accel.max(1)),
            Spec::GoldenRadial { h, w } => (h.max(w), 4 * h.max(w)),
            Spec::GoldenSpiral { .. } => return self.build().map(|(t, _)| t.kx.len()),
        };
        a.checked_mul(b)
            .ok_or_else(|| bad("trajectory size overflows".into()))
    }

    /// The trajectory and its raster quantum (samples that enter a ladder rung together).
    pub fn build(&self) -> Result<(Trajectory, usize)> {
        match *self {
            Spec::Radial {
                per,
                spokes,
                golden,
            } => Ok((traj::radial(per, spokes, golden), per)),
            Spec::Spiral {
                arms,
                turns,
                per,
                golden,
            } => Ok((traj::spiral(arms, turns, per, golden), 1)),
            Spec::Epi { h, w, accel } => Ok((traj::epi(h, w, accel), 1)),
            Spec::GoldenRadial { h, w } => Ok(traj::golden_radial_ordering(h, w)),
            Spec::GoldenSpiral { h, w, turns, per } => {
                traj::golden_spiral_ordering(h, w, turns, per)
            }
        }
    }

    /// [`Spec::build`] rotated by the owner's drawn `offset`.
    pub fn build_rotated(&self, offset: f64) -> Result<(Trajectory, usize)> {
        self.build().map(|(t, q)| (traj::rotated(&t, offset), q))
    }

    /// The owner's analytic density compensation (ones for EPI); the golden orderings have none.
    pub fn dcf(&self) -> Result<Vec<f32>> {
        match *self {
            Spec::Radial { per, spokes, .. } => traj::radial_dcf(per, spokes),
            Spec::Spiral { arms, per, .. } => Ok(traj::spiral_dcf(arms, per)),
            Spec::Epi { .. } => Ok(vec![1.0; self.samples()?]),
            _ => Err(bad("the golden orderings have no analytic dcf".into())),
        }
    }
}
