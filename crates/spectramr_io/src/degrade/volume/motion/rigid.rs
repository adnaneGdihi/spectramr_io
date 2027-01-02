//! D6 `rigid_motion` (`volume/motion_rigid.py`): the lines are split into `S = min(8, D H)` shots
//! of consecutive time; each shot sees one rotated pose and each line its own translation,
//! isotropic in mm (`max_translation` is in voxels of the phase-encode axis).
//!
//! - 3-D: three angles per shot, `R = R_z R_y R_x` on `(x, y, z)` in mm, `affine_grid` and
//!   `grid_sample` (zeros padding, align_corners false); three shifts per line. Draw `rand`, per
//!   sample `3 S` angles then `3 D H` shifts `(dz, dy, dx)`. No rotation leaves the phase alone.
//! - Multislice: one in-plane angle and one through-plane shift per shot, two shifts per line.
//!   Draw `rand`, per sample `S` angles, `S` shifts along D, then `2 D H` shifts `(dy, dx)`.
//!
//! The limits are checked after the θ = 0 return, as the owner's.

use super::super::super::super::core::error::{Error, Result};
use super::super::super::super::core::meta::Meta;
use super::super::super::draws::Kind;
use super::super::super::op_read::{endpoint_override, retired_repr};
use super::super::super::warp::{RigidMotion, affine_base};
use super::super::geometry::Mode;
use super::super::plan::VolPlan;
use super::super::timing::{line_times, shot_index};
use super::super::{Vol, VolRun};
use super::render::{Form, Render, Step};
use super::schedules::MOTION_TR_S;
use super::{MotionPlan, Phase, Poses, voxel};

const N_SHOTS: usize = 8;

/// `(max_translation px, max_rotation rad)`.
fn limits(o: &RigidMotion, theta: f64) -> Result<(f64, f64)> {
    let over = ("max_translation", o.max_translation);
    let endpoint = ("max_translation_px", o.max_translation_px);
    let (given, px) = endpoint_override("rigid_motion", over, endpoint, 10.0)?;
    let t = given.unwrap_or(theta * px);
    let r = o.max_rotation.unwrap_or(theta * 0.1);
    if t < 0.0 || r < 0.0 {
        let shown = |v: f64| retired_repr(&Meta::Float(v));
        return Err(Error::Value(format!(
            "rigid_motion: limits must be >= 0; got translation {}, rotation {}",
            shown(t),
            shown(r)
        )));
    }
    Ok((t, r))
}

type M3 = [[f32; 3]; 3];

fn product(a: M3, b: M3) -> M3 {
    let cell = |i: usize, j: usize| (0..3).fold(0f32, |s, k| s + a[i][k] * b[k][j]);
    std::array::from_fn(|i| std::array::from_fn(|j| cell(i, j)))
}

/// `rotation_matrices` of `(a_z, a_y, a_x)` as `affine_grid` rows for the extents `half` `(x, y,
/// z)` in mm.
fn rows(angles: [f32; 3], half: [f64; 3]) -> [f32; 9] {
    let [(sz, cz), (sy, cy), (sx, cx)] = angles.map(f32::sin_cos);
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let r = product(product(rz, ry), rx);
    std::array::from_fn(|n| r[n / 3][n % 3] * (half[n % 3] / half[n / 3]) as f32)
}

/// Positions in mm from the centre of an axis of `n` voxels of `v` mm.
fn centred_mm(n: usize, v: f64) -> impl Iterator<Item = f32> {
    let (mid, v) = (((n - 1) as f64 / 2.0) as f32, v as f32);
    (0..n).map(move |i| (i as f32 - mid) * v)
}

/// The `[samples, D, H]` shifts per axis from `n` leading draws on, the axes `first..3`.
fn shifts(u: &[Vec<f32>], skip: usize, t: f32, vox: [f64; 3], first: usize) -> Phase {
    let lines = (u[0].len() - skip) / (3 - first);
    let mut d = [Vec::new(), Vec::new(), Vec::new()];
    for (a, d) in d.iter_mut().enumerate().skip(first) {
        let to_voxels = (vox[1] / vox[a]) as f32;
        let from = skip + (a - first) * lines;
        for u in u {
            d.extend(u[from..from + lines].iter().map(|u| u * t * to_voxels));
        }
    }
    Phase {
        samples: u.len(),
        d,
        factor_first: false,
    }
}

impl VolRun for RigidMotion {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let (t, r) = limits(self, v.theta)?;
        let [b, _, d, h, w] = v.shape;
        let n_shots = N_SHOTS.min(d * h);
        let lines = shot_index(&line_times(v.geom, d, h, MOTION_TR_S)?, n_shots)?;
        let volume = v.geom.mode == Mode::Volume3d;
        let (per_shot, first) = if volume { (3, 0) } else { (2, 1) };
        let skip = per_shot * n_shots;
        let draw = (v.ctx).draw("rand", Kind::Uniform, b, skip + (3 - first) * d * h)?;
        let u = (0..b)
            .map(|s| Ok(draw.sample(s)?.iter().map(|u| u * 2.0 - 1.0).collect()))
            .collect::<Result<Vec<Vec<f32>>>>()?;
        let vox = voxel(v);
        let (rot, step) = (r as f32, Step { pose: b, sample: 1 });
        let each = (0..n_shots).flat_map(|p| u.iter().map(move |u| (p, u)));
        let (form, axes, q): (Form, Vec<f32>, Vec<f32>) = if volume {
            let half = [w as f64 * vox[2], h as f64 * vox[1], d as f64 * vox[0]];
            let of = |(p, u): (usize, &Vec<f32>)| {
                rows(std::array::from_fn(|a| u[3 * p + a] * rot), half)
            };
            let base = [d, h, w].into_iter().flat_map(affine_base).collect();
            (Form::Affine, base, each.flat_map(of).collect())
        } else {
            let dz = (t * vox[1] / vox[0]) as f32;
            let of = |(p, u): (usize, &Vec<f32>)| {
                let (s, c) = (u[p] * rot).sin_cos();
                [c, s, u[n_shots + p] * dz, vox[1] as f32, vox[2] as f32]
            };
            let axes = (std::iter::repeat_n(0.0, d))
                .chain(centred_mm(h, vox[1]))
                .chain(centred_mm(w, vox[2]))
                .collect();
            (Form::InPlane, axes, each.flat_map(of).collect())
        };
        // A stack is resampled along D even without rotation; a volume is not.
        let poses = (r > 0.0 || !volume).then(|| Poses {
            lines,
            count: n_shots,
            render: Render {
                form,
                axes,
                axes_step: Step::default(),
                q,
                q_step: step,
                image: vec![false; n_shots],
            },
        });
        let phase = Some(shifts(&u, skip, t as f32, vox, first));
        Ok(Some(VolPlan::Motion(MotionPlan { poses, phase })))
    }
}
