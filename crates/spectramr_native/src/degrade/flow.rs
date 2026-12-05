//! D37 `flow_ghosts` (`catalogue/flow.py::flow_ghosts_2d`, `SLICE_2D`): vessel signal modulated
//! line by line, `out = x + ifft2c(m(ky) fft2c(V x))`, `m = f32(θ max_depth) cos(f32(2π) (c(ky) +
//! φ0))`, `c = f32((f64(f32(ky TR)) / T_card) mod 1)` (`line_times` of a slice), `φ0` one uniform
//! per sample. `V` is the owner's seeded disc map (`flow_vessels._discs`): `n = 1 + min(floor(3
//! u0), 2)` of three discs, centre `(0.25 + 0.5 u) H` (and `W`), radius `max((0.04 + 0.04 u)
//! min(H, W), 1.5)`, a pixel inside when `(y - cy)^2 + (x - cx)^2 <= r^2`, all in float32.
//!
//! Draw `rand`: eleven uniforms per sample (`per_sample_rand(B, 11)`: `n`, three `(cy, cx, r)`
//! slots, `φ0`); natively the call's stream, so the vessels and phase do not depend on θ and the
//! ghost field is linear in θ. A `vessel_map` input (rank 4, broadcast, clamped to [0, 1]) replaces the discs;
//! `tr_ms` and `t_card_ms` must be finite and > 0. θ <= 0 returns the complexified `x`.
//! Equivalence given the owner's draws: `cos` libm (SLEEF in torch), the FFT pair, `FFT_RTOL`;
//! `x + ghosts` adds as torch's `a + alpha b` (`elementwise::add_alpha`). Peak memory: one complex
//! copy of the input plus `B H W` floats of vessel map.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::math::elementwise::{add_alpha, mul_real};
use super::draws::{Kind, Src};
use super::kspace::{Mul, Per, fft2c, scale};
use super::timing::line_times;
use super::{Applied, C32, Ctx};

fn positive(name: &str, v: f64) -> Result<f64> {
    if v > 0.0 && v.is_finite() {
        Ok(v)
    } else {
        Err(Error::Value(format!(
            "flow_ghosts: {name} must be a finite number > 0; got {v:?}"
        )))
    }
}

/// The owner's seeded disc map of one sample, `H W` zeros and ones.
fn discs(u: &[f32], h: usize, w: usize) -> Vec<f32> {
    let n = 1 + ((u[0] * 3.0).floor().min(2.0) as usize);
    let side = h.min(w) as f32;
    let slots: Vec<(f32, f32, f32)> = (0..n)
        .map(|k| {
            let s = &u[1 + 3 * k..];
            let cy = (0.25 + 0.5 * s[0]) * h as f32;
            let cx = (0.25 + 0.5 * s[1]) * w as f32;
            let r = ((0.04 + 0.04 * s[2]) * side).max(1.5);
            (cy, cx, r * r)
        })
        .collect();
    (0..h * w)
        .map(|i| {
            let (y, x) = ((i / w) as f32, (i % w) as f32);
            let hit = slots.iter().any(|&(cy, cx, r2)| {
                let (dy, dx) = (y - cy, x - cx);
                dy * dy + dx * dx <= r2
            });
            if hit { 1.0 } else { 0.0 }
        })
        .collect()
}

pub(super) fn flow_ghosts(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let tr = positive("tr_ms", ctx.opt("tr_ms", 50.0)?)?;
    let tc = positive("t_card_ms", ctx.opt("t_card_ms", 1000.0)?)?;
    let depth = ctx.opt("max_depth", 0.8)?;
    let [b, c, h, w] = ctx.shape;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, b, 11, 11, 0)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let (a, two_pi) = ((ctx.theta * depth) as f32, std::f64::consts::TAU as f32);
    let cycles: Vec<f32> = line_times(h, tr * 1e-3)
        .iter()
        .map(|&t| ((t / (tc * 1e-3)) % 1.0) as f32)
        .collect();
    let (n, plane) = (c * h * w, h * w);
    let given = match ctx.inputs.get("vessel_map") {
        Some(a) if a.shape.len() != 4 => {
            return Err(Error::Value(format!(
                "flow_ghosts: vessel_map must be a tensor of rank 4 like the input; got rank {}",
                a.shape.len()
            )));
        }
        Some(a) => Some(a.broadcast("flow_ghosts", ctx.shape)?),
        None => None,
    };
    let mut g = vec![C32::new(0.0, 0.0); b * n];
    let mut m = Vec::with_capacity(b * h);
    for s in 0..b {
        let us = u.sample(s)?;
        let own;
        let (v, per) = match &given {
            Some(m) => (&m[s * n..][..n], n),
            None => {
                own = discs(&us, h, w);
                (&own[..], plane)
            }
        };
        for (k, (o, &z)) in g[s * n..][..n]
            .iter_mut()
            .zip(&buf[s * n..][..n])
            .enumerate()
        {
            *o = mul_real(z, v[k % per].clamp(0.0, 1.0));
        }
        m.extend(cycles.iter().map(|&cy| a * (two_pi * (cy + us[10])).cos()));
    }
    fft2c(&mut g, h, w, Dir::Forward, ctx.threads)?;
    scale(&mut g, ctx.shape, Mul::Real(&m), Per::Line, ctx.threads)?;
    fft2c(&mut g, h, w, Dir::Inverse, ctx.threads)?;
    for (z, &q) in buf.iter_mut().zip(&g) {
        *z = add_alpha(*z, q);
    }
    Ok(Applied::Done)
}
