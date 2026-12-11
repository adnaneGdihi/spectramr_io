//! Signal level: D11 `bias` (registry), `bias_field`, `gamma`, `contrast` (core library).
//!
//! - D11: `x exp(f32(θ max_log_b) cos(fx π X + px) cos(fy π Y + py))` with `X`, `Y` torch's float32
//!   `linspace(-1, 1)` along W and H, `fx = 2 u0`, `fy = 2 u1`, `px = (2 u2) π`, `py = (2 u3) π`
//!   from four uniforms per sample; one field per sample, shared by its coils.
//! - core `bias_field`: `x (1 + f32(θ/2) (f32(a) X + f32(b) Y))`, `a`, `b = 2 (u - 0.5)` from two
//!   uniforms per call (one field for every slice).
//! - core `gamma`: `sign(x) max(|x|, 1e-6)^g` (complex: `max(|x|, 1e-6)^g x / max(|x|, 1e-6)`),
//!   `g = 1 + 0.4 θ 2 (u - 0.5)` from one uniform per call.
//! - core `contrast`: `(x - mean) s + mean`, `s = 1 + θ 0.6 (u - 0.5)`, one uniform per call; the
//!   mean over the whole call (the owner's) or each sample, as the call's `Pool` states.
//!
//! Equivalence given the owner's draws: the arithmetic follows the owner's float32 order;
//! `cos`, `exp` and `pow` are libm here and SLEEF in torch (`LEVEL_ULP` in the tests), the mean
//! is a float64 sum against torch's float32 cascade. Peak memory: one `H x W` field (D11 per
//! sample in flight, core once).

use super::super::core::error::{Error, Result};
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::math::elementwise::mul_real;
use super::super::kernels::math::elementwise::{clamp, mul_field_threads, sign, try_for_chunks};
use super::super::kernels::math::reduce::{mean, mean_complex};
use super::draws::{Kind, segments};
use super::kspace::{abs, field_mul};
use super::{Applied, C32, Ctx, DataMut, Pool};
use std::f32::consts::PI;

super::op::numbers!(Complex Bias = "bias" by bias { max_log_b = 1.2 });

fn bias(o: &Bias, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let scale = (ctx.theta * o.max_log_b) as f32;
    bias_gain(ctx, buf, "rand", |cx, cy| (scale * cx * cy).exp())
}

/// D11's per-sample `cos` of each column (`B W`) and row (`B H`), the four uniforms drawn as `draw`.
pub(crate) fn bias_tables(ctx: &Ctx, draw: &str) -> Result<(Vec<f32>, Vec<f32>)> {
    let [s, _, h, w] = ctx.shape;
    let u = ctx.draw(draw, Kind::Uniform, s, 4)?;
    let (xs, ys) = (linspace_f32(-1.0, 1.0, w), linspace_f32(-1.0, 1.0, h));
    // The `cos` of each column and row per sample; the field is the gain of the pair.
    let (mut cx, mut cy) = (Vec::with_capacity(s * w), Vec::with_capacity(s * h));
    for b in 0..s {
        let r = u.sample(b)?;
        let (fx, fy, px, py) = (r[0] * 2.0, r[1] * 2.0, r[2] * 2.0 * PI, r[3] * 2.0 * PI);
        cx.extend(xs.iter().map(|&x| (fx * PI * x + px).cos()));
        cy.extend(ys.iter().map(|&y| (fy * PI * y + py).cos()));
    }
    Ok((cx, cy))
}

/// D11's field: `x gain(cos(fx π X + px), cos(fy π Y + py))`, the four uniforms per sample drawn
/// as `draw` (D11: `exp(f32(θ max_log_b) cx cy)`; the twin's `b1` its flip-angle gain).
pub(super) fn bias_gain(
    ctx: &Ctx,
    buf: &mut [C32],
    draw: &str,
    gain: impl Fn(f32, f32) -> f32 + Sync,
) -> Result<Applied> {
    let [_, _, h, w] = ctx.shape;
    let (cx, cy) = bias_tables(ctx, draw)?;
    field_mul(ctx, None, buf, |line, row| {
        let (cx, cy) = (&cx[line / h * w..], cy[line]);
        for (f, &c) in row.iter_mut().zip(cx) {
            *f = gain(c, cy);
        }
    })?;
    Ok(Applied::Done)
}

/// The first `k` uniforms of the call (core ops draw a few scalars per call).
fn uniforms(ctx: &Ctx, k: usize) -> Result<Vec<f32>> {
    ctx.draw("rand", Kind::Uniform, 1, k)?.sample(0)
}

/// `x * v[i % v.len()]` in the output's dtype.
fn scale_planes(ctx: &Ctx, mut out: DataMut, field: &[f32]) -> Result<()> {
    match &mut out {
        DataMut::Complex(z) => mul_field_threads(None, field, field.len(), z, ctx.threads),
        DataMut::Real(x) => mul_field_threads(None, field, field.len(), x, ctx.threads),
    }
}

super::op::numbers!(Core CoreBiasField = "bias_field" by core_bias_field {});
super::op::numbers!(Core CoreGamma = "gamma" by core_gamma {});
super::op::numbers!(Core CoreContrast = "contrast" by core_contrast {});

/// Core `bias_field`'s `(θ/2, a, b)` and its `linspace` axes `(X, Y)`, for the host and device.
pub(crate) fn bias_field_setup(ctx: &Ctx) -> Result<([f32; 3], Vec<f32>, Vec<f32>)> {
    let [_, _, h, w] = ctx.shape;
    let r = uniforms(ctx, 2)?;
    let (a, b) = (
        ((f64::from(r[0]) - 0.5) * 2.0) as f32,
        ((f64::from(r[1]) - 0.5) * 2.0) as f32,
    );
    let t = (ctx.theta * 0.5) as f32;
    Ok((
        [t, a, b],
        linspace_f32(-1.0, 1.0, w),
        linspace_f32(-1.0, 1.0, h),
    ))
}

/// Core `gamma`'s exponent `g`.
pub(crate) fn gamma_exponent(ctx: &Ctx) -> Result<f32> {
    let r = uniforms(ctx, 1)?;
    Ok((1.0 + 0.4 * ctx.theta * ((f64::from(r[0]) - 0.5) * 2.0)) as f32)
}

/// Core `contrast`'s slope `s`.
pub(crate) fn contrast_slope(ctx: &Ctx) -> Result<f32> {
    let r = uniforms(ctx, 1)?;
    Ok((1.0 + ctx.theta * ((f64::from(r[0]) - 0.5) * 0.6)) as f32)
}

fn core_bias_field(_: &CoreBiasField, ctx: &Ctx, out: DataMut) -> Result<()> {
    let ([t, a, b], xs, ys) = bias_field_setup(ctx)?;
    let field: Vec<f32> = ys
        .iter()
        .flat_map(|&y| xs.iter().map(move |&x| 1.0 + t * (a * x + b * y)))
        .collect();
    scale_planes(ctx, out, &field)
}

fn core_gamma(_: &CoreGamma, ctx: &Ctx, mut out: DataMut) -> Result<()> {
    let g = gamma_exponent(ctx)?;
    let eps = 1e-6f32;
    let clamp = |m: f32| clamp(m, Some(eps), None);
    match &mut out {
        DataMut::Complex(z) => try_for_chunks(z, ctx.threads, |_, piece| {
            for v in piece.iter_mut() {
                let m = clamp(abs(*v));
                *v = mul_real(C32::new(v.re / m, v.im / m), m.powf(g));
            }
            Ok(())
        }),
        DataMut::Real(x) => try_for_chunks(x, ctx.threads, |_, piece| {
            for v in piece.iter_mut() {
                *v = sign(*v) * clamp(v.abs()).powf(g);
            }
            Ok(())
        }),
    }?;
    Ok(())
}

fn core_contrast(_: &CoreContrast, ctx: &Ctx, mut out: DataMut) -> Result<()> {
    let s = contrast_slope(ctx)?;
    let len = match &out {
        DataMut::Complex(z) => z.len(),
        DataMut::Real(x) => x.len(),
    };
    if len == 0 {
        return Err(Error::Value("contrast of an empty input".into()));
    }
    // One mean per group of `group` elements: the whole call, or each sample.
    let group = match ctx.pool {
        Pool::Call => len,
        Pool::Sample => ctx.per_sample(),
    };
    match &mut out {
        DataMut::Complex(z) => {
            let m = z
                .chunks(group)
                .map(|g| mean_complex(g, ctx.threads))
                .collect::<Result<Vec<C32>>>()?;
            try_for_chunks(z, ctx.threads, |start, piece| {
                for (g, at, n) in segments(start, piece.len(), group) {
                    for v in &mut piece[at..at + n] {
                        *v = mul_real(*v - m[g], s) + m[g];
                    }
                }
                Ok(())
            })
        }
        DataMut::Real(x) => {
            let m = x
                .chunks(group)
                .map(|g| mean(g, ctx.threads))
                .collect::<Result<Vec<f32>>>()?;
            try_for_chunks(x, ctx.threads, |start, piece| {
                for (g, at, n) in segments(start, piece.len(), group) {
                    for v in &mut piece[at..at + n] {
                        *v = (*v - m[g]) * s + m[g];
                    }
                }
                Ok(())
            })
        }
    }?;
    Ok(())
}
