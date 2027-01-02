//! Readout schedules and the vibration (`volume/motion_schedules.py`, D43 of
//! `catalogue/hardware_gradient.py`): a shift in voxels per line, a function of the time the line
//! was acquired at.
//!
//! - D29 `translation_drift`: `θ max_drift_px (2 τ - 1)`, `τ` the normalised time.
//! - D30 `sudden_motion`: `θ max_shift_px` from the median acquisition time on.
//! - D31 `random_motion`: `(2 u - 1) θ max_shift_px`, draw `rand` of `D H` uniforms per sample.
//! - D43 `mechanical_vibration`: `A sin(2π f t + 2π u1)` along `pe` or `ro` (`kz` too in 3-D),
//!   drawn by `u0` unless `axis` is given; draw `rand` of two uniforms per sample.

use super::super::super::super::core::error::{Error, Result};
use super::super::super::super::core::meta::Meta;
use super::super::super::draws::Kind;
use super::super::super::motion::{Random, Sudden, TranslationDrift, Vibration, vibration_checks};
use super::super::super::op_read::retired_repr;
use super::super::geometry::Mode;
use super::super::plan::VolPlan;
use super::super::timing::line_times;
use super::super::{Vol, VolRun};
use super::{MotionPlan, Phase, voxel};
use std::f64::consts::TAU;

/// `motion_schedules.MOTION_TR_S`.
pub(super) const MOTION_TR_S: f64 = 0.5;

/// Acquisition time of every line in float64, `[D, H]`.
pub(super) fn times(v: &Vol, tr_s: f64) -> Result<Vec<f64>> {
    let [_, _, d, h, _] = v.shape;
    let t = line_times(v.geom, d, h, tr_s)?;
    Ok(t.into_iter().map(f64::from).collect())
}

/// The plan that shifts each line by `dx` along the readout.
fn readout(samples: usize, dx: Vec<f32>) -> Option<VolPlan> {
    Some(VolPlan::Motion(MotionPlan {
        poses: None,
        phase: Some(Phase {
            samples,
            d: [Vec::new(), Vec::new(), dx],
            factor_first: true,
        }),
    }))
}

impl VolRun for TranslationDrift {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let t = times(v, MOTION_TR_S)?;
        let first = t.iter().copied().fold(f64::INFINITY, f64::min);
        let last = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (span, a) = ((last - first).max(1e-30), v.theta * self.max_drift_px);
        let dx = t
            .iter()
            .map(|t| (a * (2.0 * ((t - first) / span) - 1.0)) as f32);
        Ok(readout(1, dx.collect()))
    }
}

impl VolRun for Sudden {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let t = times(v, MOTION_TR_S)?;
        let mut sorted = t.clone();
        sorted.sort_by(f64::total_cmp);
        let (median, a) = (sorted[t.len() / 2], v.theta * self.max_shift_px);
        let dx = t.iter().map(|&t| if t >= median { a as f32 } else { 0.0 });
        Ok(readout(1, dx.collect()))
    }
}

impl VolRun for Random {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, _] = v.shape;
        let u = v.ctx.draw("rand", Kind::Uniform, b, d * h)?;
        let a = (v.theta * self.max_shift_px) as f32;
        let mut dx = vec![0f32; b * d * h];
        u.fill(0, &mut dx)?;
        dx.iter_mut().for_each(|u| *u = (*u * 2.0 - 1.0) * a);
        Ok(readout(b, dx))
    }
}

/// The index of `axis` in the names of the mode, `None` when it is drawn.
fn fixed_axis(given: &Option<Meta>, names: &[&str], mode: Mode) -> Result<Option<usize>> {
    let found = match given {
        None | Some(Meta::None) => return Ok(None),
        Some(Meta::Str(s)) => names.iter().position(|n| n == s),
        Some(_) => None,
    };
    let quoted: Vec<String> = names.iter().map(|n| format!("'{n}'")).collect();
    found.map(Some).ok_or_else(|| {
        Error::Value(format!(
            "axis must be one of ({}) in {}, got {}",
            quoted.join(", "),
            mode.name(),
            given.as_ref().map_or(String::new(), retired_repr)
        ))
    })
}

impl VolRun for Vibration {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let mode = v.geom.mode;
        let names = match mode {
            Mode::Multislice2d => &["pe", "ro"][..],
            Mode::Volume3d => &["kz", "pe", "ro"],
        };
        let fixed = fixed_axis(&self.axis, names, mode)?;
        vibration_checks(self)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let b = v.shape[0];
        let u = v.ctx.draw("rand", Kind::Uniform, b, 2)?;
        let (t, vox) = (times(v, self.tr_s)?, voxel(v));
        let first = 3 - names.len();
        let moving = |a: usize| a >= first && fixed.is_none_or(|f| f + first == a);
        let mut d = [Vec::new(), Vec::new(), Vec::new()];
        for s in 0..b {
            let r = u.sample(s)?;
            let drawn = ((r[0] * names.len() as f32).floor() as usize).min(names.len() - 1);
            let on = fixed.unwrap_or(drawn) + first;
            let a = f64::from((v.theta * self.max_amplitude_mm / vox[on]) as f32);
            let phase = TAU * f64::from(r[1]);
            for (axis, d) in d.iter_mut().enumerate().filter(|(a, _)| moving(*a)) {
                let a = if axis == on { a } else { 0.0 };
                let wave = |t: &f64| (TAU * self.frequency_hz * t + phase).sin();
                d.extend(t.iter().map(|t| (a * wave(t)) as f32));
            }
        }
        Ok(Some(VolPlan::Motion(MotionPlan {
            poses: None,
            phase: Some(Phase {
                samples: b,
                d,
                factor_first: false,
            }),
        })))
    }
}
