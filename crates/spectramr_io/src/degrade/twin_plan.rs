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
use super::super::core::shape::count;
use super::super::rng::{DrawId, Item};
use super::inputs::{Input, Values};
use super::op;
use super::twin;
use super::twin_kwargs::{SPEC, declared, unread};
use super::twin_levels::Levels;
use super::twin_side::TwinSide;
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
    /// Refuse, by name, a plan whose stages or level names the twin could not run.
    pub fn check(&self) -> Result<()> {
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
        Ok(())
    }

    /// Refuse an undersampling mask `h` lines of PE cannot realise, at the levels as the one
    /// reader bound them (`lv`). A level that reader refuses is left for the stage to raise.
    fn realisable(&self, h: usize, lv: &Levels) -> Result<()> {
        let (Ok(accel), Ok(cf)) = (lv.level("acceleration"), lv.level("center_fraction")) else {
            return Ok(());
        };
        if self.stages.iter().any(|(s, _)| s == "undersampling") && accel > 1.0 {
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
    apply_plan_side(
        shape,
        plan,
        master_seed,
        threads,
        x,
        out,
        draws,
        &mut TwinSide::default(),
    )
}

/// [`apply_plan`], collecting the twin's side outputs into `side`.
#[allow(clippy::too_many_arguments)]
pub fn apply_plan_side(
    shape: [usize; 4],
    plan: &TwinPlan,
    master_seed: Option<i128>,
    threads: usize,
    x: &[C32],
    out: &mut [C32],
    draws: &Draws,
    side: &mut TwinSide,
) -> Result<()> {
    let n = count(&shape);
    if shape.contains(&0) || n != Some(x.len()) || x.len() != out.len() {
        return Err(Error::Value(format!(
            "shape {shape:?} does not match x ({}) and out ({}) elements",
            x.len(),
            out.len()
        )));
    }
    let inputs = match &side.markers {
        Some((spec, _)) => Inputs::new(vec![Input {
            name: "foreground_mask".into(),
            shape: vec![1, 1, shape[2], shape[3]],
            values: Values::Real(
                spec.foreground(shape[2], shape[3])
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            ),
        }])?,
        None => Inputs::default(),
    };
    let (lv, sched, ctx) = planned(shape, plan, master_seed, threads, draws, &inputs)?;
    twin::run_side(&ctx, &lv, &sched, x, out, side)?;
    draws.check_used()
}

/// A planned twin call: its levels, its schedule and its context.
pub(crate) type Planned<'a> = (Levels, Vec<(Stage, f64)>, Ctx<'a>);

/// The checked plan's levels and schedule, and the twin call's context: the one rule of
/// [`apply_plan`] and of the device twin (`backend::cuda::degrade::apply_twin_plan`).
pub(crate) fn planned<'a>(
    shape: [usize; 4],
    plan: &TwinPlan,
    master_seed: Option<i128>,
    threads: usize,
    draws: &'a Draws,
    inputs: &'a Inputs,
) -> Result<Planned<'a>> {
    plan.check()?;
    let lv = op::bind(&SPEC, &plan.levels, Levels::read)?;
    plan.realisable(shape[2], &lv)?;
    let stream = master_seed
        .map(|m| {
            DrawId::Axis {
                scope: "digital_twin",
            }
            .stream(Item::Int(m))
        })
        .transpose()?;
    let ctx = Ctx {
        shape,
        theta: 0.0,
        stream,
        threads: threads.max(1),
        pool: Pool::Call,
        draws,
        inputs,
    };
    let sched = (plan.stages.iter())
        .map(|(s, t)| Ok((Stage::of(s)?, *t)))
        .collect::<Result<Vec<_>>>()?;
    Ok((lv, sched, ctx))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(levels: &[(&str, Meta)]) -> Result<()> {
        let plan = TwinPlan {
            stages: vec![("noise".into(), 1.0), ("undersampling".into(), 1.0)],
            levels: levels
                .iter()
                .map(|(k, v)| ((*k).into(), v.clone()))
                .collect(),
        };
        let x: Vec<C32> = (0..256).map(|i| C32::new(i as f32, 1.0)).collect();
        let mut out = vec![C32::new(0.0, 0.0); 256];
        apply_plan(
            [1, 1, 16, 16],
            &plan,
            Some(3),
            1,
            &x,
            &mut out,
            &Draws::default(),
        )
    }

    #[test]
    fn realisability_reads_the_levels_as_the_one_reader_binds_them() {
        let half = ("center_fraction", Meta::Float(0.5));
        let refused =
            |r: Result<()>| matches!(r, Err(Error::Value(m)) if m.contains("not realisable"));
        // 16 lines with 8 ACS lines cap the mask at 2x; a bool is 0 or 1 to the owner, never 4.
        assert!(refused(run(std::slice::from_ref(&half))));
        assert!(run(&[("acceleration", Meta::Bool(true)), half.clone()]).is_ok());
        assert!(refused(run(&[("acceleration", Meta::Int(3)), half])));
        assert!(refused(run(&[("center_fraction", Meta::Bool(true))])));
    }
}
