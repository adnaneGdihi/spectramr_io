//! Non-Cartesian orderings rasterised onto the grid: `TrajectoryFactory.get_radial_trajectory`,
//! `get_spiral_trajectory`, `trajectory_ladder.golden_*_ordering` and
//! `trajectory_raster.trajectory_bin_indices`, all in float32 in the owner's operation order.
//! Also the EPI raster of `TrajectoryFactory.get_epi_trajectory` and the analytic radial and
//! spiral density compensations that row 30 weights the adjoint with.
//!
//! Equivalence: the raster is bitwise given the owner's coordinates (`bin_indices`). The
//! coordinates follow torch's float32 `linspace` exactly, but take `sin`/`cos` from
//! `kernels::math::sincos` (the device's `rt_sincos`, so `backend/cuda/traj` builds the same bits)
//! where torch uses SLEEF, so a coordinate can differ by an ulp and move a sample across a bin
//! edge; `native/README.md` states the measured bin differences. The density sums add one
//! row in float64 and scale it by the row count, so the device needs no ordered global sum. Peak
//! memory: the trajectory (8 bytes per sample) and its bins (16 bytes per sample).

use super::super::core::error::{Error, Result};
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::math::sincos::{sincos_f32, sincos_f64};

const PI32: f32 = std::f32::consts::PI;

/// A `(2, N)` float32 trajectory in `[-pi, pi]`, `kx` then `ky`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trajectory {
    pub kx: Vec<f32>,
    pub ky: Vec<f32>,
}

/// The golden angle `pi (sqrt 5 - 1) / 2` rounded to float32 (the radial spoke step).
pub fn golden_step_f32() -> f32 {
    (std::f64::consts::PI * (5f64.sqrt() - 1.0) / 2.0) as f32
}

/// The spiral's golden interleave step `pi (3 - sqrt 5)` in float64.
pub fn spiral_golden_step() -> f64 {
    std::f64::consts::PI * (3.0 - 5f64.sqrt())
}

/// `get_radial_trajectory(num_spokes, samples_per_spoke, golden_angle)` (the owner's default
/// `samples_per_spoke` is `max(im_size)`).
pub fn radial(per_spoke: usize, spokes: usize, golden: bool) -> Trajectory {
    let r = linspace_f32(-0.5, 0.5, per_spoke);
    let ga = golden_step_f32();
    let mut t = Trajectory::default();
    for s in 0..spokes {
        let a = if golden {
            s as f32 * ga
        } else {
            s as f32 * PI32 / spokes as f32
        };
        let (sn, cs) = sincos_f32(a);
        t.kx.extend(r.iter().map(|&v| v * cs * 2.0 * PI32));
        t.ky.extend(r.iter().map(|&v| v * sn * 2.0 * PI32));
    }
    t
}

/// `GoldenAngleTrajectory(im_size, spokes, per_spoke).generate(1)[0]` (`nufft_ops.py`): spoke `s`
/// at the float64 angle `s GOLDEN_ANGLE`, its cosine and sine rounded once, times the samples
/// `linspace(-pi, pi)`. Not [`radial`]: that owner rounds the angle to float32 before its cosine,
/// which moves an edge sample of spoke 400 by about 1e-4 rad per voxel.
pub fn golden_angle_radial(per_spoke: usize, spokes: usize) -> Trajectory {
    let r = linspace_f32(-PI32, PI32, per_spoke);
    let ga = std::f64::consts::PI * (5f64.sqrt() - 1.0) / 2.0;
    let mut t = Trajectory::default();
    for s in 0..spokes {
        let a = s as f64 * ga;
        let (sn, cs) = (a.sin() as f32, a.cos() as f32);
        t.kx.extend(r.iter().map(|&v| v * cs));
        t.ky.extend(r.iter().map(|&v| v * sn));
    }
    t
}

/// `gridding.RadialDCF(spokes, per_spoke)` on `t`: the ramp `|k|`, `1 / (2 spokes)` where `|k| <=
/// 1e-6`, divided by its mean (floored at 1e-12; the mean's sum in float64, rounded once). Not
/// [`radial_dcf`], which is another owner's (`|r|` normalised to the count, zeros raised).
pub fn ramp_dcf(t: &Trajectory, spokes: usize) -> Vec<f32> {
    let centre = (1.0 / (2.0 * spokes as f64)) as f32;
    let mut d: Vec<f32> =
        t.kx.iter()
            .zip(&t.ky)
            .map(|(&x, &y)| {
                let r = (x * x + y * y).sqrt();
                if r > 1e-6 { r } else { centre }
            })
            .collect();
    let mean = (d.iter().map(|&v| f64::from(v)).sum::<f64>() / d.len().max(1) as f64) as f32;
    let mean = mean.max(1e-12);
    d.iter_mut().for_each(|v| *v /= mean);
    d
}

/// The float32 constants of the variable-density radius: the transition end `tt`, its half, the
/// linear slope `lin` and `1 - t_tr`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpiralShape {
    pub tt: f32,
    pub half: f32,
    pub lin: f32,
    pub one_m: f32,
}

impl SpiralShape {
    pub fn new(per_arm: usize) -> Self {
        // int(T_s / dt) with T_s = 40e-3 / 150 and dt = 4e-6: Python's float arithmetic.
        let n_tr = ((40.0 * 1e-3 / 150.0) / 4e-6) as usize;
        let n_tr = n_tr.min(per_arm / 4).max(1);
        let t_tr = n_tr as f64 / per_arm as f64;
        SpiralShape {
            tt: t_tr as f32,
            half: (t_tr * 0.5) as f32,
            lin: (0.5 - t_tr * 0.5) as f32,
            one_m: (1.0 - t_tr) as f32,
        }
    }

    /// The radius at the arm parameter `v` in `[0, 1]`.
    pub fn radius(&self, v: f32) -> f32 {
        if v < self.tt {
            let q = v / self.tt;
            q * q * self.tt * 0.5
        } else {
            (v - self.tt) / self.one_m * self.lin + self.half
        }
    }
}

/// The variable-density radius of one spiral arm (`t` the arm's `linspace(0, 1)`).
fn spiral_radius(per_arm: usize) -> Vec<f32> {
    let shape = SpiralShape::new(per_arm);
    let t = linspace_f32(0.0, 1.0, per_arm);
    t.iter().map(|&v| shape.radius(v)).collect()
}

/// `get_spiral_trajectory(im_size=(h, w), num_arms, num_turns, samples_per_arm,
/// variable_density=True, golden_angle)` with the default gradient limits.
pub fn spiral(arms: usize, turns: f64, per_arm: usize, golden: bool) -> Trajectory {
    let t = linspace_f32(0.0, 1.0, per_arm);
    let r = spiral_radius(per_arm);
    let turns = turns as f32;
    let theta: Vec<f32> = t.iter().map(|&v| v * 2.0 * PI32 * turns).collect();
    let golden_step = spiral_golden_step();
    let mut out = Trajectory::default();
    for a in 0..arms {
        let angle = if golden {
            a as f64 * golden_step
        } else {
            a as f64 * 2.0 * std::f64::consts::PI / arms as f64
        } as f32;
        for (&rv, &th) in r.iter().zip(&theta) {
            let (sn, cs) = sincos_f32(th + angle);
            out.kx.push(rv * cs * 2.0 * PI32);
            out.ky.push(rv * sn * 2.0 * PI32);
        }
    }
    out
}

/// `get_epi_trajectory(im_size=(h, w), acceleration)`: `h / acceleration` lines of `w` samples,
/// alternate lines reversed (`acceleration >= 1`, checked by the caller).
pub fn epi(h: usize, w: usize, acceleration: usize) -> Trajectory {
    let line = linspace_f32(-0.5, 0.5, w);
    let pe = linspace_f32(-0.5, 0.5, h / acceleration.max(1));
    let mut out = Trajectory::default();
    for (i, &ky) in pe.iter().enumerate() {
        if i % 2 == 0 {
            out.kx.extend(line.iter().map(|&v| v * 2.0 * PI32));
        } else {
            out.kx.extend(line.iter().rev().map(|&v| v * 2.0 * PI32));
        }
        out.ky.extend(std::iter::repeat_n(ky * 2.0 * PI32, w));
    }
    out
}

/// `x / (sum + eps) * numel` in float32 over `rows` identical rows, the sum one row's float64 sum
/// times `rows`, rounded once (torch sums in float32 by its own cascade: ulp-level, not bitwise).
fn normalised(v: &mut [f32], eps: f32, rows: usize) {
    let row = v.len() / rows.max(1);
    let sum = (v[..row].iter().map(|&x| f64::from(x)).sum::<f64>() * rows as f64) as f32;
    let n = v.len() as f32;
    v.iter_mut().for_each(|x| *x = *x / (sum + eps) * n);
}

/// The smallest positive value, or `None`.
fn min_positive(v: &[f32]) -> Option<f32> {
    v.iter().copied().filter(|&x| x > 0.0).reduce(f32::min)
}

/// `get_radial_trajectory`'s DCF: `|r|` per spoke normalised to its count (`+ 1e-8`), zeros
/// replaced by the smallest positive weight.
pub fn radial_dcf(per_spoke: usize, spokes: usize) -> Result<Vec<f32>> {
    let r = linspace_f32(-0.5, 0.5, per_spoke);
    let mut d: Vec<f32> = (0..spokes)
        .flat_map(|_| r.iter().map(|v| v.abs()))
        .collect();
    normalised(&mut d, 1e-8, spokes);
    let low = min_positive(&d).ok_or_else(|| {
        Error::Value(format!(
            "radial DCF of {spokes} spokes x {per_spoke} samples has no positive weight"
        ))
    })?;
    d.iter_mut().filter(|x| **x == 0.0).for_each(|x| *x = low);
    Ok(d)
}

/// `get_spiral_trajectory`'s DCF: each arm's radius with its zeros replaced by its smallest
/// positive radius (1e-6 when none), normalised to the count.
pub fn spiral_dcf(arms: usize, per_arm: usize) -> Vec<f32> {
    let r = spiral_radius(per_arm);
    let low = min_positive(&r).unwrap_or(1e-6);
    let arm: Vec<f32> = r.iter().map(|&v| if v == 0.0 { low } else { v }).collect();
    let mut d: Vec<f32> = (0..arms).flat_map(|_| arm.iter().copied()).collect();
    normalised(&mut d, 0.0, arms);
    d
}

/// `golden_radial_ordering(h, w)`: `4 max(h, w)` golden-angle spokes; quantum one spoke.
pub fn golden_radial_ordering(h: usize, w: usize) -> (Trajectory, usize) {
    (radial(h.max(w), 4 * h.max(w), true), h.max(w))
}

/// The repetition masks' spiral ordering: turns and samples per arm.
pub const REP_SPIRAL_TURNS: f64 = 4.0;
pub const REP_SPIRAL_PER_ARM: usize = 1024;

/// The golden interleaves of `golden_spiral_ordering(h, w)`: `ceil(8 h w / per_arm)`, at least 1.
pub fn spiral_arms(h: usize, w: usize, per_arm: usize) -> usize {
    (8.0 * (h * w) as f64 / per_arm as f64).ceil().max(1.0) as usize
}

/// `golden_spiral_ordering(h, w)`: `ceil(8 h w / per_arm)` golden interleaves; quantum one sample.
pub fn golden_spiral_ordering(
    h: usize,
    w: usize,
    turns: f64,
    per_arm: usize,
) -> Result<(Trajectory, usize)> {
    if per_arm == 0 || turns <= 0.0 {
        return Err(Error::Value(format!(
            "num_turns and samples_per_arm must be positive, got {turns}, {per_arm}"
        )));
    }
    let arms = spiral_arms(h, w, per_arm);
    Ok((spiral(arms, turns, per_arm, true), 1))
}

/// `_rotated(traj, offset)`: `[[c, -s], [s, c]] @ traj` in float32 (identity at 0).
pub fn rotated(t: &Trajectory, offset: f64) -> Trajectory {
    if offset == 0.0 {
        return t.clone();
    }
    let (s, c) = sincos_f64(offset);
    let (c, s) = (c as f32, s as f32);
    let kx =
        t.kx.iter()
            .zip(&t.ky)
            .map(|(&x, &y)| c * x + -s * y)
            .collect();
    let ky =
        t.kx.iter()
            .zip(&t.ky)
            .map(|(&x, &y)| s * x + c * y)
            .collect();
    Trajectory { kx, ky }
}

/// `trajectory_bin_indices`: `round((k / 2pi + 0.5) n)` (half to even), clamped to the grid.
pub fn bin_indices(t: &Trajectory, h: usize, w: usize) -> (Vec<i64>, Vec<i64>) {
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let bin = |k: f32, n: usize| {
        ((k / two_pi + 0.5) * n as f32)
            .round_ties_even()
            .clamp(0.0, (n - 1) as f32) as i64
    };
    let rows = t.ky.iter().map(|&k| bin(k, h)).collect();
    let cols = t.kx.iter().map(|&k| bin(k, w)).collect();
    (rows, cols)
}

/// `MaskGenerator._rasterize_trajectory` on one `(h, w)` plane.
pub fn raster_into(rows: &[i64], cols: &[i64], h: usize, w: usize, out: &mut [u8]) -> Result<()> {
    super::rules::plane(out, h, w)?;
    for (&r, &c) in rows.iter().zip(cols) {
        if !(0..h as i64).contains(&r) || !(0..w as i64).contains(&c) {
            return Err(Error::Index(format!("bin ({r}, {c}) outside {h}x{w}")));
        }
        out[r as usize * w + c as usize] = 1;
    }
    Ok(())
}
