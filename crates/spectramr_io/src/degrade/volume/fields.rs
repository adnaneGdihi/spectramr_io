//! `blocks/volume_fields.py::smooth_random_field`: per sample a sum of `n_modes = 4` cosines, each
//! up to `max_cycles = 1.5` cycles per FOV per axis with a random phase, scaled to unit peak, on
//! the owner's normalised `(D, H, W)` grid (`2 (i - n // 2) / n`). Draw `rand`: 16 uniforms per
//! sample (`[4, 4]`: three frequencies and a phase per mode), the owner's `torch.rand((4, 4))`
//! taken sample after sample. Equivalence: float32 as the owner's, `cos` fdlibm against SLEEF.

use super::super::super::core::error::Result;
use super::super::super::kernels::math::sincos::sincos_f32;
use super::super::C32;
use super::super::Ctx;
use super::super::draws::Kind;

const N_MODES: usize = 4;
const MAX_CYCLES: f32 = 1.5;

/// The 16 uniforms per sample of `rand` (`[B, 4, 4]`) the field is built from.
pub(super) fn smooth_draws(ctx: &Ctx, b: usize) -> Result<Vec<f32>> {
    let draw = ctx.draw("rand", Kind::Uniform, b, N_MODES * 4)?;
    let mut u = Vec::with_capacity(b * N_MODES * 4);
    for bi in 0..b {
        u.extend(draw.sample(bi)?);
    }
    Ok(u)
}

/// The owner's normalised coordinate `2 (i - n // 2) / n` along an axis of `n`.
pub(crate) fn axis(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 2.0 * ((i as f32 - (n / 2) as f32) / n as f32))
        .collect()
}

/// The `[B, D, H, W]` field of unit peak per sample from [`smooth_draws`]' uniforms; `cos` is
/// `sincos_f32` (fdlibm, bitwise with the device's `rt_sincos`).
pub(super) fn smooth_from(u: &[f32], [b, d, h, w]: [usize; 4]) -> Vec<f32> {
    let (zs, ys, xs) = (axis(d), axis(h), axis(w));
    let vol = d * h * w;
    let mut out = vec![0f32; b * vol];
    for bi in 0..b {
        let modes: Vec<([f32; 3], f32)> = u[bi * N_MODES * 4..(bi + 1) * N_MODES * 4]
            .chunks(4)
            .map(|m| {
                let f = |v: f32| (2.0 * v - 1.0) * MAX_CYCLES;
                (
                    [f(m[0]), f(m[1]), f(m[2])],
                    2.0 * std::f32::consts::PI * m[3],
                )
            })
            .collect();
        let field = &mut out[bi * vol..(bi + 1) * vol];
        for (k, &z) in zs.iter().enumerate() {
            for (j, &y) in ys.iter().enumerate() {
                for (i, &x) in xs.iter().enumerate() {
                    let mut s = 0f32;
                    for (f, ph) in &modes {
                        let arg = std::f32::consts::PI * (f[0] * z + f[1] * y + f[2] * x);
                        s += sincos_f32(arg + ph).1;
                    }
                    field[(k * h + j) * w + i] = s;
                }
            }
        }
        let peak = field
            .iter()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(f32::MIN_POSITIVE);
        field.iter_mut().for_each(|v| *v /= peak);
    }
    out
}

/// `out = x * scale[b, k, h, w]` broadcast over the coils, `x` `[B, C, D, H, W]`.
pub(super) fn scale_by(x: &[C32], scale: &[f32], [b, c, d, h, w]: [usize; 5], out: &mut [C32]) {
    let vol = d * h * w;
    for bi in 0..b {
        for ci in 0..c {
            let r = (bi * c + ci) * vol..(bi * c + ci + 1) * vol;
            for ((o, z), s) in out[r.clone()].iter_mut().zip(&x[r]).zip(&scale[bi * vol..]) {
                *o = *z * *s;
            }
        }
    }
}
