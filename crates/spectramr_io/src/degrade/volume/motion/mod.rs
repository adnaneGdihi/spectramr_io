//! The motion axes on volumes and multislice stacks (`volume/motion_rigid.py`,
//! `volume/motion_pulsatile.py`, `volume/motion_schedules.py`, `catalogue/motion_*.py`,
//! `catalogue/hardware_gradient.py`). Each one is the same two steps on k-space lines `(slice or
//! kz, ky)`: every line is taken from the pose the object had when it was acquired ([`Poses`]),
//! then gains the phase of its own translation ([`Phase`]); the inverse FFT over the encoded axes
//! gives the image.
//!
//! - [`schedules`]: `translation_drift`, `sudden_motion`, `random_motion` and
//!   `mechanical_vibration`, a phase only. An interleaved stack runs the first three as the 2-D
//!   axis on every slice (`per_slice`), as the owner does; a sequential one runs here.
//! - [`rigid`]: `rigid_motion`, a rotated pose per shot and a translation per line.
//! - [`cyclic`]: `pulsatile_motion` and `respiratory_motion`, a pose per cardiac or breathing
//!   state (the breathing shift along an encoded axis is a phase).
//! - [`states`]: `local_intermittent_motion` and `gradient_scaling_drift`, a pose per state.
//!
//! Equivalence given the owner's draws: torch's 3-D `grid_sample` rule is bitwise given the grid;
//! the grids differ from torch's by the last bit of `sin`, `cos`, `exp` and of `affine_grid`'s
//! matrix product, the rest is FFT rounding. Peak memory of a host call: one sample's volume (the
//! rendered pose) and its grid (three floats per voxel), and a phase table of one volume (one per
//! sample when the shifts are drawn per sample).

mod cyclic;
pub(crate) mod render;
mod rigid;
mod schedules;
mod states;
#[cfg(test)]
mod tests;

use super::super::super::core::error::Result;
use super::super::super::core::scoped_par::try_for_each_run;
use super::super::super::kernels::fft::{Conv, Dir, transform_threads};
use super::super::super::kernels::interp::grid_sample::grid_sample_3d;
use super::super::C32;
use super::super::gradwarp::GradientScalingDrift;
use super::super::kplan::C;
use super::super::kspace::{Mul, Per, centred_freqs, cis, ramp, scale};
use super::super::motion::{Random, Sudden, TranslationDrift, Vibration};
use super::super::regional::LocalIntermittent;
use super::super::respiratory::RespiratoryMotion;
use super::super::warp::{Pulsatile, RigidMotion, Space};
use super::geometry::Mode;
use super::noise::folded;
use super::{BOTH, NO_DETAIL, OpSpec, Vol, VolOp, boxed};
use render::Render;

pub(super) fn ops() -> [VolOp; 9] {
    [
        op!(TranslationDrift, BOTH, &[], &[], NO_DETAIL),
        op!(Sudden, BOTH, &[], &[], NO_DETAIL),
        op!(Random, BOTH, &["rand"], &[], NO_DETAIL),
        op!(RigidMotion, BOTH, &["rand"], &[], NO_DETAIL),
        op!(Pulsatile, BOTH, &["phase0"], &[], NO_DETAIL),
        op!(RespiratoryMotion, BOTH, &["t0"], &[], NO_DETAIL),
        op!(LocalIntermittent, BOTH, &["rand", "block"], &[], NO_DETAIL),
        op!(GradientScalingDrift, BOTH, &["rand"], &[], NO_DETAIL),
        op!(Vibration, BOTH, &["rand"], &[], NO_DETAIL),
    ]
}

/// One call: where its lines come from (`None`: the image itself) and their phase.
pub(crate) struct MotionPlan {
    pub poses: Option<Poses>,
    pub phase: Option<Phase>,
}

/// The pose of each line, `[D, H]`, and how the `count` poses are rendered.
pub(crate) struct Poses {
    pub lines: Vec<usize>,
    pub count: usize,
    pub render: Render,
}

/// The shift in voxels of each line along `(kz, ky, kx)`, `[samples, D, H]` per axis and empty for
/// an axis that does not move; the line gains `exp(-2πi Σ f_a d_a)`.
pub(crate) struct Phase {
    /// 1 (shared by the batch) or `B`.
    pub samples: usize,
    pub d: [Vec<f32>; 3],
    /// The owner rounds `(-2π f_x) d_x` for the readout schedules and `-2π (Σ f_a d_a)` elsewhere.
    pub factor_first: bool,
}

impl Phase {
    /// Whether the phase varies along a readout line.
    pub(crate) fn along_readout(&self) -> bool {
        !self.d[2].is_empty()
    }

    /// The angle of line `l` (sample-major) at the frequencies `f`.
    fn angle(&self, l: usize, f: [f32; 3]) -> f32 {
        if self.factor_first {
            return (C * f[2]) * self.d[2][l];
        }
        let sum = (self.d.iter().zip(f))
            .filter(|(d, _)| !d.is_empty())
            .fold(0f32, |s, (d, f)| s + f * d[l]);
        C * sum
    }

    fn apply(&self, v: &Vol, k: &mut [C32]) -> Result<()> {
        let [_, _, d, h, w] = v.shape;
        let (fz, fy, fx) = (centred_freqs(d), centred_freqs(h), centred_freqs(w));
        let angle = |l: usize, x: f32| {
            let r = l % (d * h);
            self.angle(l, [fz[r / h], fy[r % h], x])
        };
        let lines = self.samples * d * h;
        let shape = folded(v).shape;
        if self.along_readout() {
            let t = ramp(lines, w, |l, x| angle(l, fx[x]), v.threads)?;
            return scale(k, shape, Mul::Complex(&t), Per::Point, v.threads);
        }
        let m: Vec<C32> = (0..lines).map(|l| cis(angle(l, 0.0))).collect();
        scale(k, shape, Mul::Complex(&m), Per::Line, v.threads)
    }
}

/// The unit voxel when the geometry has no size, as `voxel_mm_or_unit`.
fn voxel(v: &Vol) -> [f64; 3] {
    v.geom.voxel_mm.unwrap_or([1.0; 3])
}

/// The centred unitary FFT of whole stacks `[n, D', H, W]` over the encoded axes, with or without
/// the readout.
fn encoded(v: &Vol, buf: &mut [C32], slices: usize, readout: bool, dir: Dir) -> Result<()> {
    let [_, _, _, h, w] = v.shape;
    let planes = buf.len() / (h * w);
    let volume = v.geom.mode == Mode::Volume3d;
    let (shape, axes): (&[usize], &[usize]) = match (volume, readout) {
        (false, true) => (&[planes, h, w], &[1, 2]),
        (false, false) => (&[planes, h, w], &[1]),
        (true, true) => (&[planes / slices, slices, h, w], &[1, 2, 3]),
        (true, false) => (&[planes / slices, slices, h, w], &[1, 2]),
    };
    transform_threads(None, buf, shape, axes, dir, Conv::Centred, v.threads)
}

/// Every line of `out` from its pose, each pose transformed over the encoded axes (`readout`: the
/// readout too). A multislice pose renders only the slices that have a line in it.
fn gather(p: &Poses, v: &Vol, x: &[C32], out: &mut [C32], readout: bool) -> Result<()> {
    let [_, c, d, h, w] = v.shape;
    let (plane, n) = (h * w, c * d * h * w);
    let volume = v.geom.mode == Mode::Volume3d;
    let mut z = vec![C32::new(0.0, 0.0); n];
    let mut grid = Vec::new();
    for pose in 0..p.count {
        let used = |k: &usize| volume || p.lines[k * h..(k + 1) * h].contains(&pose);
        let slices: Vec<usize> = (0..d).filter(used).collect();
        let m = slices.len();
        let z = &mut z[..c * m * plane];
        for (s, (x, out)) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).enumerate() {
            if p.render.image[pose] {
                for (i, o) in z.chunks_exact_mut(plane).enumerate() {
                    let at = (i / m * d + slices[i % m]) * plane;
                    o.copy_from_slice(&x[at..at + plane]);
                }
            } else {
                if s == 0 || p.render.per_sample() {
                    p.render.grid(v, (pose, s), &slices, &mut grid)?;
                }
                let (padding, corners) = p.render.form.rule();
                let to = [m, h, w];
                grid_sample_3d(
                    x,
                    [1, c, d, h, w],
                    &grid,
                    to,
                    z,
                    padding,
                    corners,
                    v.threads,
                )?;
            }
            encoded(v, z, m, readout, Dir::Forward)?;
            let z = &*z;
            try_for_each_run(out, w, v.threads, |first, run| -> Result<()> {
                for (o, row) in run.chunks_exact_mut(w).zip(first..) {
                    let (coil, line) = (row / (d * h), row % (d * h));
                    if p.lines[line] == pose {
                        let slot = slices.partition_point(|&k| k < line / h);
                        let at = ((coil * m + slot) * h + line % h) * w;
                        o.copy_from_slice(&z[at..at + w]);
                    }
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// The plan on the host. A pose and a shift without a readout part act on whole readout lines, so
/// finite input skips the readout transform where it would cancel, and takes it once after the
/// gather where a readout phase needs it. A non-finite value takes the full transform per pose,
/// which is how the owner spreads it.
pub(super) fn run_host(p: &MotionPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [_, _, d, _, w] = v.shape;
    let along = p.phase.as_ref().is_some_and(Phase::along_readout);
    let full = Space::hybrid_if_finite(x) == Space::KSpace;
    match &p.poses {
        Some(poses) => {
            gather(poses, v, x, out, full)?;
            if along && !full {
                let shape = [out.len() / w, w];
                let conv = Conv::Centred;
                transform_threads(None, out, &shape, &[1], Dir::Forward, conv, v.threads)?;
            }
        }
        None => {
            out.copy_from_slice(x);
            encoded(v, out, d, along || full, Dir::Forward)?;
        }
    }
    if let Some(phase) = &p.phase {
        phase.apply(v, out)?;
    }
    encoded(v, out, d, along || full, Dir::Inverse)
}
