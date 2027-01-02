//! Two axes with a few object states in time.
//!
//! - `local_intermittent_motion` (`catalogue/motion_local.py`): for `round(θ max_block_fraction D
//!   H)` lines consecutive in time the region of each sample, a smooth bump of semi-axes 0.2 to
//!   0.4 of the half FOV, is displaced by `θ peak_mm` in a direction on the sphere; the other
//!   lines see the image itself. Draws `rand` (8 uniforms per sample) and `block` (one float64
//!   uniform per call, the block's position), the 2-D axis' names and checks.
//! - D42 `gradient_scaling_drift` (`catalogue/hardware_gradient.py`): `n_states` shots, state `p`
//!   scaled about the centre by `1 + ε_a` per axis, `ε_a = ± θ max_scale (f + (1 - f) τ)`, the
//!   sign drawn per sample and axis (`rand`, 3 uniforms per sample); a stack is not scaled along D.

use super::super::super::super::core::error::Result;
use super::super::super::draws::{Kind, call_uniform_f64};
use super::super::super::gradwarp::{GradientScalingDrift, drift_checks, drift_state};
use super::super::super::grid::mm_axis;
use super::super::super::kspace::centred_freqs;
use super::super::super::poses::region_term;
use super::super::super::regional::{LocalIntermittent, axis_region, checks};
use super::super::geometry::Mode;
use super::super::plan::VolPlan;
use super::super::timing::{line_times, shot_index};
use super::super::{Vol, VolRun};
use super::render::{Form, Render, Step, displaced};
use super::{MotionPlan, Poses, voxel};

fn posed(lines: Vec<usize>, count: usize, render: Render) -> Option<VolPlan> {
    Some(VolPlan::Motion(MotionPlan {
        poses: Some(Poses {
            lines,
            count,
            render,
        }),
        phase: None,
    }))
}

impl VolRun for LocalIntermittent {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        checks(self)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let n = d * h;
        let block = (v.theta * self.max_block_fraction * n as f64).round_ties_even() as usize;
        let at = call_uniform_f64(v.ctx.draws, v.ctx.stream, "block", 0)?;
        let start = (at * (n - block) as f64).floor() as usize;
        if block == 0 {
            return Ok(None);
        }
        let rank = shot_index(&line_times(v.geom, d, h, self.tr_s)?, n)?;
        let moving = |r: &usize| usize::from((start..start + block).contains(r));
        let u = v.ctx.draw("rand", Kind::Uniform, b, 8)?;
        let (peak, vox) = ((v.theta * self.peak_mm) as f32, voxel(v).map(|v| v as f32));
        let (mut axes, mut q) = (Vec::with_capacity(b * (d + h + w)), Vec::new());
        for s in 0..b {
            let r = u.sample(s)?;
            for (a, n) in [d, h, w].into_iter().enumerate() {
                let (centre, semi) = axis_region(n, r[a], r[3 + a]);
                axes.extend(
                    centred_freqs(n)
                        .iter()
                        .map(|&f| region_term(n, f, centre, semi)),
                );
            }
            let (sin_phi, cos_phi) = (r[6] * std::f64::consts::TAU as f32).sin_cos();
            let cos_b = 2.0 * r[7] - 1.0;
            let sin_b = (1.0 - cos_b * cos_b).max(0.0).sqrt();
            q.extend([peak, cos_b, sin_b * sin_phi, sin_b * cos_phi]);
            q.extend(vox);
        }
        let step = Step { pose: 0, sample: 1 };
        let render = Render {
            form: Form::Region,
            axes,
            axes_step: step,
            q,
            q_step: step,
            image: vec![true, false],
        };
        Ok(posed(rank.iter().map(moving).collect(), 2, render))
    }
}

impl VolRun for GradientScalingDrift {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let states = drift_checks(self)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, w] = v.shape;
        let u = v.ctx.draw("rand", Kind::Uniform, b, 3)?;
        let volume = v.geom.mode == Mode::Volume3d;
        let lines = shot_index(&line_times(v.geom, d, h, 1.0)?, states)?;
        let u = (0..b).map(|s| u.sample(s)).collect::<Result<Vec<_>>>()?;
        let at = [d, h, w].map(|n| mm_axis(n, 1.0));
        let mut axes = Vec::with_capacity(states * b * (d + h + w));
        for p in 0..states {
            let e = drift_state(self, v.theta, (p, states));
            for u in &u {
                for (a, at) in at.iter().enumerate() {
                    let on = if a > 0 || volume { 1.0 } else { 0.0 };
                    let sign = if u[a] >= 0.5 { on } else { -on };
                    axes.extend(displaced(at.len(), |i| e * sign * at[i]));
                }
            }
        }
        let render = Render {
            form: Form::Axes,
            axes,
            axes_step: Step { pose: b, sample: 1 },
            q: Vec::new(),
            q_step: Step::default(),
            image: vec![false; states],
        };
        Ok(posed(lines, states, render))
    }
}
