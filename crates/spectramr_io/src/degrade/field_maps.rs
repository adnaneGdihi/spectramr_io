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
//!   `external_b0_field` input is refused (the owner's delegate drops it). Strength 0 returns the
//!   complexified `x` where the owner rounds through the FFT pair.
//!
//! Equivalence given the owner's draws: the map in the owner's float32 order (bitwise), `exp`,
//! `cos`, `sin` libm against SLEEF and the owner's FFT round trip (`FFT_RTOL`). Peak memory: in
//! place, plus one complex and one float32 factor per `(sample, pixel)`.

use super::super::core::error::Result;
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::select::peak_abs;
use super::draws::Kind;
use super::kspace::{Mul, Per, cis, scale};
use super::op_read::endpoint_override;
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
/// `c (X X)`, `c X Y` is `(c X) Y`, and a trailing scale `s` multiplies last. Terms are applied
/// one row at a time, so each pixel sees the same operation sequence as a per-pixel fold while
/// the term and scale are chosen once per row: a per-pixel fold let LLVM multiply by the
/// unset payload of a `None` scale, a stale subnormal costing an assist per term and pixel.
pub(super) fn poly2(terms: &[(f32, Mono, Option<f32>)], h: usize, w: usize) -> Vec<f32> {
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut out = vec![0f32; h * w];
    for (row, &y) in out.chunks_exact_mut(w.max(1)).zip(&ys) {
        for (k, &(c, m, s)) in terms.iter().enumerate() {
            let (first, cy, cyy) = (k == 0, c * y, c * (y * y));
            match m {
                Mono::One => put(row, &xs, first, s, |_| c),
                Mono::X => put(row, &xs, first, s, |x| c * x),
                Mono::Y => put(row, &xs, first, s, |_| cy),
                Mono::X2 => put(row, &xs, first, s, |x| c * (x * x)),
                Mono::Y2 => put(row, &xs, first, s, |_| cyy),
                Mono::Xy => put(row, &xs, first, s, |x| c * x * y),
            }
        }
    }
    out
}

/// One term `t(x) s` into a row: stored on the first term, otherwise added as `acc + t`.
#[inline(always)]
fn put(row: &mut [f32], xs: &[f32], first: bool, s: Option<f32>, t: impl Fn(f32) -> f32) {
    let it = row.iter_mut().zip(xs);
    match (first, s) {
        (true, None) => it.for_each(|(o, &x)| *o = t(x)),
        (true, Some(s)) => it.for_each(|(o, &x)| *o = t(x) * s),
        (false, None) => it.for_each(|(o, &x)| *o += t(x)),
        (false, Some(s)) => it.for_each(|(o, &x)| *o += t(x) * s),
    }
}

super::op::opts!(Complex B0 = "b0" by b0 {
    strength: Option<f64> = opt_given(),
    max_strength: f64 = opt(1.0),
});

/// D10 past its checks and draw: `θ max_strength` (or the given strength) in float64 and the six
/// coefficients `f32(randn) strength` per sample; `None` at strength 0.
pub(crate) fn b0_setup(o: &B0, ctx: &Ctx) -> Result<Option<(f64, Vec<f32>)>> {
    let over = ("strength", o.strength);
    let (given, max) = endpoint_override("b0", over, ("max_strength", o.max_strength), 1.0)?;
    let strength_d = given.unwrap_or(ctx.theta * max);
    let strength = strength_d as f32;
    let z = ctx.draw("randn", Kind::Normal, ctx.shape[0], 6)?;
    if strength == 0.0 {
        return Ok(None);
    }
    let mut c = Vec::with_capacity(6 * ctx.shape[0]);
    for s in 0..ctx.shape[0] {
        c.extend(z.sample(s)?.iter().map(|&v| v * strength));
    }
    Ok(Some((strength_d, c)))
}

pub(super) fn b0(o: &B0, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some((strength_d, coef)) = b0_setup(o, ctx)? else {
        return Ok(Applied::Done);
    };
    let [b, _, h, w] = ctx.shape;
    let pi = std::f32::consts::PI;
    let (mut ph, mut drop) = (Vec::with_capacity(b * h * w), Vec::with_capacity(b * h * w));
    for s in 0..b {
        let c = &coef[6 * s..6 * s + 6];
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
        ph.extend(f.iter().map(|&v| cis(pi * v)));
        let g: Vec<f32> = (0..h * w)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                let gy = if y + 1 < h { f[i + w] - f[i] } else { 0.0 };
                let gx = if x + 1 < w { f[i + 1] - f[i] } else { 0.0 };
                gy * gy + gx * gx
            })
            .collect();
        let den = peak_abs(&g, |v| v, 1e-12);
        let k = -(4.0 * strength_d) as f32;
        drop.extend(g.iter().map(|&v| (k * (v / den)).exp()));
    }
    scale(buf, ctx.shape, Mul::Complex(&ph), Per::Point, ctx.threads)?;
    scale(buf, ctx.shape, Mul::Real(&drop), Per::Point, ctx.threads)?;
    Ok(Applied::Computed)
}
