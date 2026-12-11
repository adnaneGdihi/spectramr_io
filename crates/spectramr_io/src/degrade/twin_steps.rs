//! The twin's non-field stages as plans ([`Step`]), so the host chain ([`super::twin`]) and the
//! device chain (`backend::cuda::degrade::twin`) apply one stage from one owner of its options,
//! levels and draws. A field stage (`b0`, `b0_distortion`, `b1`, `chemical_shift`,
//! `eddy_current`, `gradient_nonlinearity`, `magic_angle`) is [`Step::Field`]: the host runs it
//! in place, and the device stage has no body for it yet.

use super::super::core::error::Result;
use super::draws::Kind;
use super::factor::{Window, run_window};
use super::interference::{self, SpikeNoise, Tones};
use super::kplan::{self, KPlan};
use super::noise::{self, ComplexGaussian};
use super::twin::CLEAN_DB;
use super::twin_levels::Levels;
use super::twin_stage::Stage;
use super::{C32, Ctx, undersample, warp, windows};

/// The stages planned here; every other stage is a field stage ([`Step::Field`]).
pub(crate) const PLANNED: [Stage; 7] = [
    Stage::Motion,
    Stage::Gibbs,
    Stage::SpikeNoise,
    Stage::RfZipper,
    Stage::Noise,
    Stage::Undersampling,
    Stage::RfCrosstalk,
];

pub(crate) enum Step<'a> {
    Field,
    /// `rigid_motion` with the rotation scale.
    Rigid(warp::RigidMotion, f64),
    Window(Window),
    Spike(SpikeNoise),
    /// `None`: no tone at a zero ratio.
    Tones(Option<Tones<'a>>),
    Noise(ComplexGaussian),
    K(KPlan<'a>),
    Skip,
}

/// Stage `stage`'s plan under its own context `sub`; `n_noise` is the call's noise normal count
/// (the undersampling permutation's sub-stream is `n_noise + 1`, as the twin draws it).
pub(crate) fn step<'a>(sub: &Ctx<'a>, lv: &Levels, stage: Stage, n_noise: u64) -> Result<Step<'a>> {
    if !PLANNED.contains(&stage) {
        return Ok(Step::Field);
    }
    Ok(match stage {
        Stage::Motion => {
            let s = lv.level("motion_severity")?.max(0.0);
            let px = lv.level("max_translation_mm")? / lv.voxel_mm()? * s;
            let o = warp::RigidMotion {
                max_translation: None,
                max_translation_px: px,
                max_rotation: None,
            };
            Step::Rigid(o, lv.level("max_rotation")? * s)
        }
        Stage::Gibbs if lv.level("gibbs_truncation")? < 1.0 => {
            let o = windows::Gibbs {
                min_truncation_radius: lv.level("gibbs_truncation")?,
                truncation_fraction: None,
            };
            Step::Window(windows::gibbs_window(&o, sub)?)
        }
        Stage::Gibbs => Step::Skip,
        Stage::SpikeNoise => Step::Spike(SpikeNoise {
            max_probability: lv.level("spike_probability")?,
            probability: None,
        }),
        Stage::RfZipper => Step::Tones(interference::zipper_plan(
            sub,
            lv.level("rf_zipper_location")?,
            lv.level("rf_zipper_intensity")?,
        )?),
        Stage::Noise => {
            let u = sub.draw("u", Kind::Uniform, 1, 1)?.sample(0)?[0];
            let (lo, hi) = lv.snr()?;
            let (lo, hi) = (lo as f32, hi as f32);
            let target = lo + u * (hi - lo);
            Step::Noise(ComplexGaussian {
                snr_max_db: CLEAN_DB,
                snr_min_db: f64::from(target),
            })
        }
        Stage::Undersampling => {
            let r = 1.0 + (lv.level("acceleration")? - 1.0) * sub.theta;
            if lv.level("acceleration")? > 1.0 && r > 1.0 {
                let cf = lv.level("center_fraction")?;
                Step::K(undersample::twin_plan(sub, r, cf, n_noise + 1)?)
            } else {
                Step::Skip
            }
        }
        Stage::RfCrosstalk => Step::Window(windows::rf_crosstalk_window(
            sub,
            lv.level("crosstalk_fraction")?,
        )?),
        _ => Step::Field,
    })
}

/// A non-field step on the host; `false` for [`Step::Field`], which the caller runs.
pub(crate) fn run_step(sub: &Ctx, step: Step, buf: &mut [C32]) -> Result<bool> {
    match step {
        Step::Field => return Ok(false),
        Step::Rigid(o, scale) => _ = warp::rigid_scaled(&o, sub, buf, scale)?,
        Step::Window(w) => _ = run_window(sub, buf, w)?,
        Step::Spike(o) => _ = interference::spike_noise(&o, sub, buf)?,
        Step::Tones(Some(t)) => _ = interference::add_planned_tones(sub, buf, &t)?,
        Step::Noise(o) => _ = noise::complex_gaussian(&o, sub, buf)?,
        Step::K(p) => _ = kplan::run(sub, buf, p)?,
        Step::Tones(None) | Step::Skip => {}
    }
    Ok(true)
}
