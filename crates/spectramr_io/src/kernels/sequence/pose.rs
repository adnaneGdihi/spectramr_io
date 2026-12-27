//! Rigid motion: one pose of the object per excitation, `r_scanner = R r_object + d`.

use super::Grid;
use crate::core::error::{Error, Result};
use crate::pulseq::{Period, Program};

/// A rotation (rows) and a shift in metres.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub rot: [[f64; 3]; 3],
    pub d: [f64; 3],
}

impl Pose {
    pub fn apply(&self, r: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|a| (0..3).map(|b| self.rot[a][b] * r[b]).sum::<f64>() + self.d[a])
    }

    /// `R k`.
    pub fn unturned(&self, k: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|a| (0..3).map(|b| self.rot[a][b] * k[b]).sum())
    }

    /// `R^T k`.
    pub fn turned(&self, k: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|b| (0..3).map(|a| self.rot[a][b] * k[a]).sum())
    }
}

/// How the object turns during a play: not at all, about z only, or about any axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turns {
    None,
    InPlane,
    Any,
}

impl Turns {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "in_plane" => Ok(Turns::InPlane),
            "any" => Ok(Turns::Any),
            _ => Err(Error::Value(format!(
                "play: turns must be 'in_plane' or 'any', got {name:?}"
            ))),
        }
    }

    /// The largest `|response|` of a cell to a coherence at `k` as written.
    pub(super) fn response(self, grid: &Grid, k: [f64; 3]) -> f64 {
        match self {
            Turns::None => grid.response(k).abs(),
            Turns::InPlane => grid.response([0.0, 0.0, k[2]]).abs(),
            Turns::Any => 1.0,
        }
    }
}

/// The distinct poses and which of them each excitation takes; empty for a still object.
#[derive(Clone, Debug, Default)]
pub struct Poses {
    pub poses: Vec<Pose>,
    pub of_excitation: Vec<usize>,
}

impl Poses {
    pub fn count(&self) -> usize {
        self.poses.len().max(1)
    }

    pub fn turns(&self) -> Turns {
        let far = |of: &dyn Fn(usize, usize) -> bool| {
            self.poses.iter().any(|p| {
                (0..9).any(|i| of(i / 3, i % 3) && p.rot[i / 3][i % 3] != f64::from(i % 4 == 0))
            })
        };
        if far(&|a, b| a == 2 || b == 2) {
            Turns::Any
        } else if far(&|_, _| true) {
            Turns::InPlane
        } else {
            Turns::None
        }
    }

    /// The pose of `period`, `None` for a still object.
    pub fn of(&self, period: &Period) -> Option<usize> {
        self.of_excitation.get(period.excitation).copied()
    }

    pub fn current(&self, i: usize) -> Option<&Pose> {
        self.poses.get(i)
    }

    pub fn check(&self, p: &Program) -> Result<()> {
        if self.poses.is_empty() && self.of_excitation.is_empty() {
            return Ok(());
        }
        let excitations = p.periods.last().map_or(0, |p| p.excitation + 1);
        if self.of_excitation.len() != excitations {
            return Err(Error::Value(format!(
                "play: one pose is needed per excitation, {excitations}, got {}",
                self.of_excitation.len()
            )));
        }
        if self.of_excitation.iter().any(|&i| i >= self.poses.len()) {
            return Err(Error::Value("play: a pose index is out of range".into()));
        }
        let finite = |p: &Pose| p.rot.iter().flatten().chain(&p.d).all(|v| v.is_finite());
        if !self.poses.iter().all(finite) {
            return Err(Error::Value("play: a pose is not finite".into()));
        }
        Ok(())
    }
}
