//! D20 `geometric_warp` (`slice2d/geometric.py::degrade_geometric_warp`, family vi), image space:
//! one smooth displacement per call, `dx = Σ_m sin(π fx_m X + π fy_m Y + φ_m)`, `dy = Σ_m cos(π
//! fx_m X - π fy_m Y + φ_m)` on torch's `linspace(-1, 1)` grid, `f = 3 u`, `φ = 2π u`, scaled so
//! the peak displacement is `θ max_amplitude_px` pixels (align_corners units, peak floored at
//! 1e-12), then `grid_sample` (border, align_corners true) of every sample's complex image into
//! the output. θ <= 0 returns the complexified `x`.
//!
//! Draw `rand`, `3 n_modes` uniforms per call (`torch.rand(3, n_modes, 1, 1)`: `fx`, `fy`, `φ`),
//! shared by the batch; natively variates `0 .. 3 n_modes` of the stream, so the field does not
//! depend on θ. Equivalence given the draws: the field in the owner's float32 order (the mode sum
//! in mode order), `sin`/`cos` libm against SLEEF, `θ amp / peak` as torch's `reciprocal(peak) *
//! (θ amp)`; the sampling bitwise given the grid. Peak memory: the grid and the field, `4 H W`
//! float32, beyond the output.

use super::super::core::error::{Error, Result};
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::kernels::select::peak_abs;
use super::super::masks::traj::linspace_f32;
use super::draws::Kind;
use super::{Applied, C32, Ctx};

pub(super) fn geometric_warp(ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let amp = ctx.opt("max_amplitude_px", 16.0)?;
    let modes = match ctx.opt_int("n_modes", 5) {
        Ok(n) if n >= 0 => n as usize,
        Ok(n) => {
            return Err(Error::Value(format!(
                "geometric_warp: n_modes must be >= 0; got {n}"
            )));
        }
        Err(v) => {
            return Err(Error::Type(format!(
                "geometric_warp: n_modes must be an int; got {}",
                v.py_repr()
            )));
        }
    };
    if ctx.theta <= 0.0 {
        out.copy_from_slice(x);
        return Ok(Applied::Done);
    }
    let [b, c, h, w] = ctx.shape;
    let r = ctx.draw("rand", Kind::Uniform, 1, 3 * modes)?.sample(0)?;
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let (pi, two_pi) = (std::f64::consts::PI as f32, std::f64::consts::TAU as f32);
    let (mut dx, mut dy) = (vec![0f32; h * w], vec![0f32; h * w]);
    for m in 0..modes {
        let (fx, fy, ph) = (r[m] * 3.0, r[modes + m] * 3.0, r[2 * modes + m] * two_pi);
        let (ax, ay) = (fx * pi, fy * pi);
        for (i, (sx, sy)) in dx.iter_mut().zip(dy.iter_mut()).enumerate() {
            let (gx, gy) = (ax * xs[i % w], ay * ys[i / w]);
            *sx += ((gx + gy) + ph).sin();
            *sy += ((gx - gy) + ph).cos();
        }
    }
    let (px, py) = (
        (2.0 / (w.max(2) - 1) as f64) as f32,
        (2.0 / (h.max(2) - 1) as f64) as f32,
    );
    let mag: Vec<f32> = dx
        .iter()
        .zip(&dy)
        .map(|(&u, &v)| {
            let (u, v) = (u / px, v / py);
            (u * u + v * v).sqrt()
        })
        .collect();
    let s = (1.0 / peak_abs(&mag, |v| v, 1e-12)) * (ctx.theta * amp) as f32;
    let mut grid = Vec::with_capacity(2 * h * w);
    for i in 0..h * w {
        grid.extend([xs[i % w] + dx[i] * s, ys[i / w] + dy[i] * s]);
    }
    let n = c * h * w;
    for (img, dst) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).take(b) {
        grid_sample_2d(
            img,
            [1, c, h, w],
            &grid,
            [h, w],
            dst,
            Padding::Border,
            true,
            ctx.threads,
        )?;
    }
    Ok(Applied::Done)
}
