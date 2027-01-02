//! Cardiac and breathing motion, a pose per quantised state of the cycle.
//!
//! - D7 `pulsatile_motion` (`volume/motion_pulsatile.py`): line `l` sees the phase `(2π f t_l +
//!   φ0) mod 2π` in one of `n_phase_bins` bins; a bin's pose is the radial field `peak env(r) r`
//!   (isotropic in mm, `peak = θ max_amplitude_px voxel_pe`) times the sine of the bin's centre.
//!   Draw `phase0`: one float64 uniform per call, which the owner adds in radians, so the origin
//!   covers 1 rad of the cycle (the 2-D axis draws it over the whole cycle).
//! - D33 `respiratory_motion` (`catalogue/motion_respiratory.py`): the 2-D axis' model and checks
//!   (`respiratory.rs`) at the volume's line times, with `si_axis = "slice"` and `ap_axis = "pe"`
//!   by default. A shift along an encoded axis is a phase; along the slices of a stack it moves
//!   the rendered pose.

use super::super::super::super::core::error::{Error, Result};
use super::super::super::draws::call_uniform_f64;
use super::super::super::grid::mm_axis;
use super::super::super::poses::distinct;
use super::super::super::respiratory::{self, RespiratoryMotion};
use super::super::super::timing::breathing_state;
use super::super::super::warp::Pulsatile;
use super::super::geometry::Mode;
use super::super::plan::VolPlan;
use super::super::{Vol, VolRun};
use super::render::{Form, Render, Step, displaced};
use super::schedules::times;
use super::{MotionPlan, Phase, Poses, voxel};
use std::f64::consts::{PI, TAU};

/// torch's `a % b` for `b > 0`.
fn remainder(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r < 0.0 { r + b } else { r }
}

impl VolRun for Pulsatile {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (bins, amp) = (self.n_phase_bins, self.max_amplitude_px);
        if bins.is_nan() || bins.fract() != 0.0 || bins < 1.0 {
            return Err(Error::Value(format!(
                "pulsatile_motion: n_phase_bins must be >= 1; got {bins}"
            )));
        }
        if amp < 0.0 {
            return Err(Error::Value(format!(
                "pulsatile_motion: max_amplitude_px must be >= 0; got {amp}"
            )));
        }
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let t = times(v, self.tr_s)?;
        let phase0 = call_uniform_f64(v.ctx.draws, v.ctx.stream, "phase0", 0)?;
        let bin = |t: &f64| {
            let phase = remainder(TAU * self.base_freq_hz * t + phase0, TAU);
            (phase / TAU * bins).clamp(0.0, bins - 1.0) as usize
        };
        let (lines, used) = distinct(&t.iter().map(bin).collect::<Vec<_>>());
        let [_, _, d, h, w] = v.shape;
        let vox = voxel(v);
        let half = ([d, h, w].iter().zip(vox)).fold(0f64, |m, (n, v)| m.max((n / 2) as f64 * v));
        let half = if half == 0.0 { 1.0 } else { half } as f32;
        let axes = ([d, h, w].into_iter().zip(vox))
            .flat_map(|(n, v)| mm_axis(n, v))
            .map(|v| v / half)
            .collect();
        let peak = (v.theta * amp * vox[1]) as f32;
        let [vz, vy, vx] = vox.map(|v| v as f32);
        let q = used.iter().flat_map(|&p| {
            let pulse = ((p as f64 + 0.5) * 2.0 * PI / bins).sin() as f32;
            [pulse, peak, vz, vy, vx]
        });
        Ok(Some(VolPlan::Motion(MotionPlan {
            poses: Some(Poses {
                count: used.len(),
                render: Render {
                    form: Form::Pulse,
                    axes,
                    axes_step: Step::default(),
                    q: q.collect(),
                    q_step: Step { pose: 1, sample: 0 },
                    image: vec![false; used.len()],
                },
                lines,
            }),
            phase: None,
        })))
    }
}

impl VolRun for RespiratoryMotion {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let (si, ap) = respiratory::resolve_axes(self, ("slice", "pe"), true)?;
        let model = respiratory::checks(self)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let t0 = call_uniform_f64(v.ctx.draws, v.ctx.stream, "t0", 0)?;
        let u = breathing_state(&times(v, self.tr_s)?, model.trace, self.period_s, t0);
        let u_ref = model.reference(&u);
        let shift_px = v.theta * self.peak_si_mm / voxel(v)[si];
        let scale = v.theta * self.peak_ap_scale;
        let encoded = si > 0 || v.geom.mode == Mode::Volume3d;
        let size = [v.shape[2], v.shape[3], v.shape[4]];
        let poses = (scale > 0.0 || !encoded).then(|| {
            let (lines, levels) = model.levels(&u, u_ref);
            let slices = if encoded { 0.0 } else { shift_px };
            let axes = levels.iter().flat_map(|level| {
                let f = (1.0 / (1.0 + scale * level) - 1.0) as f32;
                let dz = (level * slices) as f32;
                (0..3).flat_map(move |a| {
                    let (n, mid) = (size[a], (size[a] / 2) as f32);
                    displaced(n, |i| {
                        let r = if a == ap { (i as f32 - mid) * f } else { 0.0 };
                        if a == 0 { r - dz } else { r }
                    })
                })
            });
            Poses {
                count: levels.len(),
                render: Render {
                    form: Form::Axes,
                    axes: axes.collect(),
                    axes_step: Step { pose: 1, sample: 0 },
                    q: Vec::new(),
                    q_step: Step::default(),
                    image: levels.iter().map(|&l| l == 0.0).collect(),
                },
                lines,
            }
        });
        let phase = (encoded && shift_px > 0.0).then(|| {
            let mut d = [Vec::new(), Vec::new(), Vec::new()];
            d[si] = (u.iter().map(|u| ((u - u_ref) * shift_px) as f32)).collect();
            Phase {
                samples: 1,
                d,
                factor_first: false,
            }
        });
        Ok(Some(VolPlan::Motion(MotionPlan { poses, phase })))
    }
}
