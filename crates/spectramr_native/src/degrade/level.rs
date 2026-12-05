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
use super::super::core::scoped_par;
use super::super::kernels::math::elementwise::mul_real;
use super::super::kernels::math::elementwise::{sign, try_for_chunks};
use super::super::kernels::math::reduce::{mean, mean_complex};
use super::super::masks::traj::linspace_f32;
use super::draws::{Kind, Src, segments};
use super::{Applied, C32, Ctx, DataMut, Pool};
use std::f32::consts::PI;

pub(super) fn bias(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let max_log_b = ctx.opt("max_log_b", 1.2)?;
    let [s, _, h, w] = ctx.shape;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, s, 4, 4, 0)?;
    let (xs, ys) = (linspace_f32(-1.0, 1.0, w), linspace_f32(-1.0, 1.0, h));
    let scale = (ctx.theta * max_log_b) as f32;
    let n = ctx.per_sample();
    let mut field = vec![0f32; h * w];
    for (b, sample) in buf.chunks_mut(n).enumerate() {
        let r = u.sample(b)?;
        let (fx, fy, px, py) = (r[0] * 2.0, r[1] * 2.0, r[2] * 2.0 * PI, r[3] * 2.0 * PI);
        let cx: Vec<f32> = xs.iter().map(|&x| (fx * PI * x + px).cos()).collect();
        scoped_par::try_for_each_run(&mut field, w, ctx.threads, |first, rows| -> Result<()> {
            for (row, &y) in rows.chunks_mut(w).zip(&ys[first..]) {
                let cy = (fy * PI * y + py).cos();
                for (f, &c) in row.iter_mut().zip(&cx) {
                    *f = (scale * c * cy).exp();
                }
            }
            Ok(())
        })?;
        scale_by_field(sample, &field, ctx.threads)?;
    }
    Ok(Applied::Done)
}

/// Each `H x W` plane of `buf` times `field` (complex multiply by `(f, 0)`), plane by plane.
fn scale_by_field(buf: &mut [C32], field: &[f32], threads: usize) -> Result<()> {
    scoped_par::try_for_each_run(buf, field.len(), threads, |_, planes| -> Result<()> {
        for plane in planes.chunks_mut(field.len()) {
            for (z, &f) in plane.iter_mut().zip(field) {
                *z = mul_real(*z, f);
            }
        }
        Ok(())
    })
}

/// The first `k` uniforms of the call (core ops draw a few scalars per call).
fn uniforms(ctx: &Ctx, k: usize) -> Result<Vec<f32>> {
    Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, 1, k, k, 0)?.sample(0)
}

/// `x * v[i % v.len()]` in the output's dtype.
fn scale_planes(ctx: &Ctx, mut out: DataMut, field: &[f32]) -> Result<Applied> {
    let hw = field.len();
    match &mut out {
        DataMut::Complex(z) => scale_by_field(z, field, ctx.threads),
        DataMut::Real(x) => scoped_par::try_for_each_run(x, hw, ctx.threads, |_, planes| {
            for plane in planes.chunks_mut(hw) {
                for (v, &f) in plane.iter_mut().zip(field) {
                    *v *= f;
                }
            }
            Ok(())
        }),
    }?;
    Ok(Applied::Done)
}

pub(super) fn core_bias_field(ctx: &Ctx, out: DataMut) -> Result<Applied> {
    let [_, _, h, w] = ctx.shape;
    let r = uniforms(ctx, 2)?;
    let (a, b) = (
        ((f64::from(r[0]) - 0.5) * 2.0) as f32,
        ((f64::from(r[1]) - 0.5) * 2.0) as f32,
    );
    let t = (ctx.theta * 0.5) as f32;
    let (xs, ys) = (linspace_f32(-1.0, 1.0, w), linspace_f32(-1.0, 1.0, h));
    let field: Vec<f32> = ys
        .iter()
        .flat_map(|&y| xs.iter().map(move |&x| 1.0 + t * (a * x + b * y)))
        .collect();
    scale_planes(ctx, out, &field)
}

pub(super) fn core_gamma(ctx: &Ctx, mut out: DataMut) -> Result<Applied> {
    let r = uniforms(ctx, 1)?;
    let offset = (f64::from(r[0]) - 0.5) * 2.0;
    let g = (1.0 + 0.4 * ctx.theta * offset) as f32;
    let eps = 1e-6f32;
    let clamp = |m: f32| if m < eps { eps } else { m };
    match &mut out {
        DataMut::Complex(z) => try_for_chunks(z, ctx.threads, |_, piece| {
            for v in piece.iter_mut() {
                let m = clamp(v.re.hypot(v.im));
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
    Ok(Applied::Done)
}

pub(super) fn core_contrast(ctx: &Ctx, mut out: DataMut) -> Result<Applied> {
    let r = uniforms(ctx, 1)?;
    let s = (1.0 + ctx.theta * ((f64::from(r[0]) - 0.5) * 0.6)) as f32;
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
    Ok(Applied::Done)
}
