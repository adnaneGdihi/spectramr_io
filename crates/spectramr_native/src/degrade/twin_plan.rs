//! The digital twin as one planned call (`DigitalTwinDegradation`, `digital_twin/forward_pass.py`):
//! the enabled stages in the twin's order, each at its own effective corruption factor
//! (`_get_effective_cf` at the training factor, resolved by the owner when the plan is built), and
//! the twin's levels (its kwargs, `snr_range`, the scanner profile's field scale, dwell, shift and
//! fat fraction, the voxel size). [`degrade::apply`]'s `twin_native` source runs one factor for
//! every stage; this is the same stages with one each.
//!
//! The receiver noise is a stage of every plan (the twin always runs it, at its own factor).
//! Draws: injected as `<stage>.<name>`, else each stage's stream keyed by the call's master seed
//! (`twin.rs`); no master seed and a native draw raises. Equivalence: each stage's own (`twin.rs`).

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::rng::{DrawId, Item};
use super::op;
use super::twin;
use super::twin_kwargs::{SPEC, declared, unread};
use super::twin_levels::Levels;
use super::twin_stage::{ORDER, Stage};
use super::{C32, Ctx, Draws, Inputs, Pool};

/// What one planned twin call runs.
pub struct TwinPlan {
    /// `(stage, effective corruption factor)` in the twin's order; `noise` is always present.
    pub stages: Vec<(String, f64)>,
    /// The twin's levels by name: the kwargs of `twin_kwargs::LEVELS`, `magic_angle_tissue_class`
    /// and the plan-only names of `twin_levels::EXTRAS`.
    pub levels: Vec<(String, Meta)>,
}

/// A level a plan may set: a name of [`SPEC`] other than the kwargs no stage reads.
fn known(level: &str) -> bool {
    declared(level) && unread().all(|k| k != level)
}

impl TwinPlan {
    /// Refuse, by name, a plan the twin could not run on `h` lines of PE.
    pub fn check(&self, h: usize) -> Result<()> {
        let names: Vec<&str> = self.stages.iter().map(|(s, _)| s.as_str()).collect();
        let want: Vec<&str> = ORDER
            .iter()
            .copied()
            .filter(|s| names.contains(s))
            .collect();
        if let Some(bad) = names.iter().find(|s| !ORDER.contains(s)) {
            return Err(Error::Value(format!(
                "the twin has no stage {bad:?}; stages: {ORDER:?}"
            )));
        }
        if names != want {
            return Err(Error::Value(format!(
                "twin stages {names:?} must be unique and in the twin's order {want:?}"
            )));
        }
        if !names.contains(&"noise") {
            return Err(Error::Value(
                "a twin plan always runs the receiver noise; list the `noise` stage".into(),
            ));
        }
        if let Some((s, t)) = self.stages.iter().find(|(_, t)| !t.is_finite()) {
            return Err(Error::Value(format!("stage {s:?}: corruption factor {t}")));
        }
        if let Some((k, _)) = self.levels.iter().find(|(k, _)| !known(k)) {
            return Err(Error::Type(format!(
                "twin plan rejects level {k:?}: unexpected keyword argument {k:?}"
            )));
        }
        let level = |n: &str| self.levels.iter().find(|(k, _)| k == n).map(|(_, v)| v);
        let num = |n: &str, d: f64| match level(n) {
            Some(Meta::Float(v)) => *v,
            Some(Meta::Int(v)) => *v as f64,
            _ => d,
        };
        let (accel, cf) = (num("acceleration", 4.0), num("center_fraction", 0.08));
        if names.contains(&"undersampling") && accel > 1.0 {
            let cap = h as f64 / ((h as f64 * cf) as i64).max(1) as f64;
            if accel > cap {
                return Err(Error::Value(format!(
                    "physics.digital_twin.acceleration={accel} is not realisable: {h} lines with \
                     center_fraction={cf} cap the mask at {cap:.2}x"
                )));
            }
        }
        Ok(())
    }
}

/// `plan` on `x` `(slices, C, PE, RO)` into `out`, as one twin of `PE x RO` pixels.
pub fn apply_plan(
    shape: [usize; 4],
    plan: &TwinPlan,
    master_seed: Option<i128>,
    threads: usize,
    x: &[C32],
    out: &mut [C32],
    draws: &Draws,
) -> Result<()> {
    let n = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    if shape.contains(&0) || n != Some(x.len()) || x.len() != out.len() {
        return Err(Error::Value(format!(
            "shape {shape:?} does not match x ({}) and out ({}) elements",
            x.len(),
            out.len()
        )));
    }
    plan.check(shape[2])?;
    let lv = op::bind(&SPEC, &plan.levels, Levels::read)?;
    let stream = master_seed
        .map(|m| {
            DrawId::Axis {
                scope: "digital_twin",
            }
            .stream(Item::Int(m))
        })
        .transpose()?;
    let inputs = Inputs::default();
    let ctx = Ctx {
        shape,
        theta: 0.0,
        stream,
        threads: threads.max(1),
        pool: Pool::Call,
        draws,
        inputs: &inputs,
    };
    let sched = (plan.stages.iter())
        .map(|(s, t)| Ok((Stage::of(s)?, *t)))
        .collect::<Result<Vec<_>>>()?;
    twin::run(&ctx, &lv, &sched, x, out)?;
    draws.check_used()
}
