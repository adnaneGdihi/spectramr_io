//! Smooth image-domain fields on 2-D slices (family iv):
//!
//! - D18 `coil_miscal` (`slice2d/fields.py::degrade_coil_sensitivity_miscal`): the image times
//!   `1 + f32(θ max_relative_error) e`, `e = mean_m cos((fx_m π) X + (fy_m π) Y + ph_m)` over four
//!   modes on torch's float32 `linspace(-1, 1)` grid, `fx = 3 u[0..4]`, `fy = 3 u[4..8]`,
//!   `ph = 2π u[8..12]` for twelve uniforms per sample (draw `rand`, the owner's
//!   `per_sample_rand(B, 3, 4, 1, 1)`); natively the call's stream, so a sample's map does not
//!   depend on the batch and the deviation is linear in θ (nested). No θ shortcut: at θ = 0 the
//!   owner multiplies by exactly one, which a non-finite input turns to NaN as here.
//!
//! Equivalence given the owner's draws: `cos` libm (SLEEF in torch) and the four-term mean in
//! order, an ulp or two of the map. Reads `x` and writes `out` in one pass. Peak memory: one
//! float32 map per thread (per sample when the samples are fewer than the threads).

use super::super::core::error::Result;
use super::super::kernels::math::axis::linspace_f32;
use super::draws::Kind;
use super::kspace::field_mul;
use super::{Applied, C32, Ctx};

super::op::numbers!(Gather CoilMiscal = "coil_miscal" by miscal { max_relative_error = 1.0 });

fn miscal(o: &CoilMiscal, ctx: &Ctx, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    coil_miscal(ctx, (ctx.theta * o.max_relative_error) as f32, x, out)
}

/// `out = x` times the map, one pass.
fn coil_miscal(ctx: &Ctx, a: f32, x: &[C32], out: &mut [C32]) -> Result<Applied> {
    let [b, _, h, w] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, b, 12)?;
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let (pi, two_pi) = (std::f32::consts::PI, std::f64::consts::TAU as f32);
    let modes = (0..b)
        .map(|s| {
            let p = u.sample(s)?;
            Ok((0..4)
                .map(|k| (p[k] * 3.0 * pi, p[4 + k] * 3.0 * pi, p[8 + k] * two_pi))
                .collect::<Vec<(f32, f32, f32)>>())
        })
        .collect::<Result<Vec<_>>>()?;
    field_mul(ctx, Some(x), out, |line, row| {
        let (y, modes) = (ys[line % h], &modes[line / h]);
        for (v, &x) in row.iter_mut().zip(&xs) {
            let sum = modes.iter().fold(0f32, |acc, &(fx, fy, ph)| {
                acc + (fx * x + fy * y + ph).cos()
            });
            *v = 1.0 + a * (sum / 4.0);
        }
    })?;
    Ok(Applied::Done)
}
