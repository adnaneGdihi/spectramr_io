//! Smooth field maps and their off-resonance application (family iv), one owner each:
//! [`poly2`] evaluates the owners' second-order polynomial maps on torch's `linspace(-1, 1)`
//! grid, and [`b0`] applies a map as phase plus intra-voxel-dephasing dropout.
//!
//! - D10 `b0` (`slice2d/fields.py::_delegate_b0` -> `digital_twin/fields.py::
//!   simulate_b0_inhomogeneity`): `f = c0 X^2 + c1 Y^2 + c2 X Y + c3 X + c4 Y + c5`,
//!   `c = randn(6) strength` per sample, `strength = θ max_strength` unless given (raises if
//!   both are given with a changed endpoint); the image times `exp(i π f)` then times
//!   `exp(-4 strength g / max(max g, 1e-12))`, `g` the squared forward differences (zero past the
//!   last row and column). Draw `randn`, six normals per sample (the owner's `per_sample_randn`
//!   under `rng_scope(seed)`); natively the call's stream, so the map is linear in θ. The
//!   `external_b0_field` seam is not offered (it needs a kernel input). Strength 0 returns the
//!   complexified `x` where the owner rounds through the FFT pair.
//!
//! Equivalence given the owner's draws: the map in the owner's float32 order (bitwise), `exp`,
//! `cos`, `sin` libm against SLEEF and the owner's FFT round trip (`FFT_RTOL`). Peak memory: in
//! place, plus one complex and one float32 factor per `(sample, pixel)`.

use super::super::core::error::Result;
use super::super::masks::traj::linspace_f32;
use super::draws::{Kind, Src};
use super::kspace::{Mul, Per, scale};
use super::{Applied, C32, Ctx};

/// A monomial of the normalised grid.
#[derive(Clone, Copy)]
pub(super) enum Mono {
    One,
    X,
    Y,
    X2,
    Y2,
    Xy,
}

/// `sum_k (c_k m_k) s_k` over `H W` in order, each term as the owners write it: `c X^2` is
/// `c (X X)`, `c X Y` is `(c X) Y`, and a trailing scale `s` multiplies last.
pub(super) fn poly2(terms: &[(f32, Mono, Option<f32>)], h: usize, w: usize) -> Vec<f32> {
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut out = Vec::with_capacity(h * w);
    for &y in &ys {
        for &x in &xs {
            let mut acc: Option<f32> = None;
            for &(c, m, s) in terms {
                let mut t = match m {
                    Mono::One => c,
                    Mono::X => c * x,
                    Mono::Y => c * y,
                    Mono::X2 => c * (x * x),
                    Mono::Y2 => c * (y * y),
                    Mono::Xy => c * x * y,
                };
                if let Some(s) = s {
                    t *= s;
                }
                acc = Some(acc.map_or(t, |a| a + t));
            }
            out.push(acc.unwrap_or(0.0));
        }
    }
    out
}

pub(super) fn b0(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (given, max) = ctx.endpoint_override("b0", "strength", "max_strength", 1.0)?;
    let strength_d = given.unwrap_or(ctx.theta * max);
    let strength = strength_d as f32;
    let [b, _, h, w] = ctx.shape;
    let z = Src::new(ctx.draws, ctx.stream, "randn", Kind::Normal, b, 6, 6, 0)?;
    if strength == 0.0 {
        return Ok(Applied::Done);
    }
    let pi = std::f32::consts::PI;
    let (mut ph, mut drop) = (Vec::with_capacity(b * h * w), Vec::with_capacity(b * h * w));
    for s in 0..b {
        let r = z.sample(s)?;
        let c: Vec<f32> = r.iter().map(|&v| v * strength).collect();
        let f = poly2(
            &[
                (c[0], Mono::X2, None),
                (c[1], Mono::Y2, None),
                (c[2], Mono::Xy, None),
                (c[3], Mono::X, None),
                (c[4], Mono::Y, None),
                (c[5], Mono::One, None),
            ],
            h,
            w,
        );
        ph.extend(f.iter().map(|&v| {
            let a = pi * v;
            C32::new(a.cos(), a.sin())
        }));
        let g: Vec<f32> = (0..h * w)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                let gy = if y + 1 < h { f[i + w] - f[i] } else { 0.0 };
                let gx = if x + 1 < w { f[i + 1] - f[i] } else { 0.0 };
                gy * gy + gx * gx
            })
            .collect();
        let top = g.iter().fold(f32::NEG_INFINITY, |m, &v| {
            if m.is_nan() || v.is_nan() {
                f32::NAN
            } else {
                m.max(v)
            }
        });
        let den = if top.is_nan() { top } else { top.max(1e-12) };
        let k = -(4.0 * strength_d) as f32;
        drop.extend(g.iter().map(|&v| (k * (v / den)).exp()));
    }
    scale(buf, ctx.shape, Mul::Complex(&ph), Per::Point, ctx.threads)?;
    scale(buf, ctx.shape, Mul::Real(&drop), Per::Point, ctx.threads)?;
    Ok(Applied::Done)
}
