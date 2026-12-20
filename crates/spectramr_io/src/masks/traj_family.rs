//! The trajectory accelerator families `radial` / `golden_angle` and `spiral`
//! (`accelerators/trajectory.py`, `trajectory_ladder.py`): one fixed golden-angle ordering per grid,
//! a rung keeps a prefix of it plus a fixed ACS core, so the cascade nests by construction.
//!
//! The ordering, its raster and the ladder are deterministic, so there is nothing to draw: a mask
//! is bitwise the owner's given the owner's float32 trajectory (injected as the flat bin of every
//! sample, `Draws::ranking`); the native ordering takes `sin`/`cos` from the crate's libm where the
//! owner's torch uses SLEEF, which `traj.rs` states the bin disagreement of. The ladder of a grid
//! is built once per process and shared by every plane and timestep (the owner caches per
//! accelerator).

use super::super::core::error::{Error, Result};
use super::rank::Ladder;
use super::rules::center_patch;
use super::schedule::Schedule;
use super::spec::Spec;
use super::traj;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// `COVERAGE_CEILING`: a rasterised ordering reaches at most this share of the grid.
pub const COVERAGE_CEILING: f64 = 0.75;
const CACHE_MAX: usize = 8;

/// The sample ordering a trajectory family sweeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sweep {
    /// Golden-angle spokes, whole spokes per rung.
    Radial,
    /// One spiral arm, interleaves rotated by the golden angle, one sample per step.
    Spiral { turns: f64, per_arm: usize },
}

type Key = (u8, u64, usize, usize, usize, u64);

fn cache() -> &'static Mutex<HashMap<Key, Arc<Ladder>>> {
    static C: OnceLock<Mutex<HashMap<Key, Arc<Ladder>>>> = OnceLock::new();
    C.get_or_init(Mutex::default)
}

impl Sweep {
    pub fn name(&self) -> &'static str {
        match self {
            Sweep::Radial => "radial",
            Sweep::Spiral { .. } => "spiral",
        }
    }

    fn spec(&self, h: usize, w: usize) -> Spec {
        match *self {
            Sweep::Radial => Spec::GoldenRadial { h, w },
            Sweep::Spiral { turns, per_arm } => Spec::GoldenSpiral {
                h,
                w,
                turns,
                per: per_arm,
            },
        }
    }

    fn key(&self, core: f64, h: usize, w: usize) -> Key {
        match *self {
            Sweep::Radial => (0, 0, 0, h, w, core.to_bits()),
            Sweep::Spiral { turns, per_arm } => (1, turns.to_bits(), per_arm, h, w, core.to_bits()),
        }
    }

    /// The shared ladder of this sweep on an `(h, w)` grid with the ACS `core` fraction.
    pub fn ladder(&self, core: f64, h: usize, w: usize) -> Result<Arc<Ladder>> {
        let key = self.key(core, h, w);
        let hit = cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned();
        if let Some(l) = hit {
            return Ok(l);
        }
        let (t, quantum) = self.spec(h, w).build()?;
        let (rows, cols) = traj::bin_indices(&t, h, w);
        let mut patch = vec![0u8; h * w];
        center_patch(&mut patch, h, w, core)?;
        let l = Arc::new(Ladder::new(&rows, &cols, h, w, quantum, &patch)?);
        let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
        if c.len() >= CACHE_MAX {
            c.clear();
        }
        c.insert(key, l.clone());
        Ok(l)
    }

    /// The ladder of the owner's samples, given as the flat bin (`row * w + col`) of each.
    fn injected(&self, bins: &[i64], core: f64, h: usize, w: usize) -> Result<Ladder> {
        let quantum = match self {
            Sweep::Radial => h.max(w),
            Sweep::Spiral { .. } => 1,
        };
        let (rows, cols): (Vec<i64>, Vec<i64>) = bins
            .iter()
            .map(|&b| (b.div_euclid(w as i64), b.rem_euclid(w as i64)))
            .unzip();
        let mut patch = vec![0u8; h * w];
        center_patch(&mut patch, h, w, core)?;
        Ladder::new(&rows, &cols, h, w, quantum, &patch)
    }

    /// The mask at `fraction`: the identity at 1, else the core plus the shortest whole-quantum
    /// prefix that reaches it. `bins` are the owner's samples, empty for the native ordering.
    pub fn mask_into(
        &self,
        (h, w): (usize, usize),
        core: f64,
        fraction: f64,
        bins: &[i64],
        out: &mut [u8],
    ) -> Result<()> {
        if fraction >= 1.0 {
            out.fill(1);
            return Ok(());
        }
        let refuse = |e: Error| Error::Value(format!("{}: {e}", self.name()));
        if bins.is_empty() {
            let l = self.ladder(core, h, w)?;
            let s = l.sample_count(fraction).map_err(refuse)?;
            return l.mask_into(s, out);
        }
        let l = self.injected(bins, core, h, w)?;
        let s = l.sample_count(fraction).map_err(refuse)?;
        l.mask_into(s, out)
    }

    /// What the device reads: per bin its first-hit sample (`-1` in the core), and per fraction the
    /// prefix length (`inf` for the identity, `NaN` when the ordering cannot reach it).
    pub fn device_columns(
        &self,
        core: f64,
        (h, w): (usize, usize),
        fractions: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let l = self.ladder(core, h, w)?;
        let table = l
            .first()
            .iter()
            .zip(l.core())
            .map(|(&f, &k)| if k != 0 { -1.0 } else { f as f64 })
            .collect();
        let samples = fractions
            .iter()
            .map(|&f| match f >= 1.0 {
                true => f64::INFINITY,
                false => l.sample_count(f).map_or(f64::NAN, |s| s as f64),
            })
            .collect();
        Ok((table, samples))
    }
}

/// `_fixed_trajectory_core`: the ACS fraction kept at every rung, the declared floor capped by the
/// tightest budget of the ladder, so a core that shrank per rung cannot let the prefix grow.
pub fn fixed_core(s: &Schedule, center_fraction: f64) -> Result<f64> {
    let guaranteed = match s.min_center_fraction {
        None => center_fraction,
        Some(floor) => floor.min(center_fraction).max(0.0),
    };
    let mut tightest = f64::INFINITY;
    for t in 0..s.num_timesteps as i64 {
        tightest = tightest.min(s.fraction(t)?);
    }
    Ok(guaranteed.min(tightest))
}

/// `validate_ladder_reachable`: a rung with `1 < R < 1 / COVERAGE_CEILING` asks for more of the
/// grid than any trajectory covers; the owner refuses it when the accelerator is built.
pub fn validate_reachable(s: &Schedule, family: &str) -> Result<()> {
    let floor = 1.0 / COVERAGE_CEILING;
    for t in 0..s.num_timesteps as i64 {
        let r = s.factor(t)?;
        if 1.0 + 1e-9 < r && r < floor {
            return Err(Error::Value(format!(
                "{family}: rung t={t} declares R={r:.4}, which needs {:.1}% of k-space. A \
                 rasterised {family} trajectory covers at most {:.0}% of the grid, so rungs must \
                 be R=1 or R >= {floor:.4}.",
                100.0 / r,
                COVERAGE_CEILING * 100.0
            )));
        }
    }
    Ok(())
}
