//! Flow on a slice (`catalogue/flow.py`, `SLICE_2D`), both ops on the owner's vessel map `V`
//! ([`vessels`]): the seeded discs (`flow_vessels._discs`: `n = 1 + min(floor(3 u0), 2)` of three
//! discs, centre `(0.25 + 0.5 u) H` (and `W`), radius `max((0.04 + 0.04 u) min(H, W), 1.5)`, a
//! pixel inside when `(y - cy)^2 + (x - cx)^2 <= r^2`, all in float32), or a `vessel_map` input
//! (rank 4, broadcast, clamped to [0, 1]).
//!
//! - D37 `flow_ghosts` (`flow_ghosts_2d`): vessel signal modulated line by line, `out = x +
//!   ifft2c(m(ky) fft2c(V x))`, `m = f32(θ max_depth) cos(f32(2π) (c(ky) + φ0))`, `c =
//!   f32((f64(f32(ky TR)) / T_card) mod 1)` (`line_times` of a slice), `φ0` one uniform per sample.
//!   Equivalence: `cos` libm (SLEEF in torch), the FFT pair, `FFT_RTOL`; `x + ghosts` adds as
//!   torch's `a + alpha b` (`elementwise::add_alpha`). Peak memory: one complex copy of the input.
//! - D38 `flow_voids` (`flow_voids_2d`): image-space gain `1 - V f32(1 - f)`, `f = max(0, 1 - v
//!   (TE / 2) / thk)` (spin-echo washout, `v = θ max_velocity_cm_s` in mm/ms), `thk = voxel_mm[0]`
//!   or 5 mm without a voxel size; the input keeps its dtype (a real image stays real). Bitwise
//!   given the draws (float32 products, no transcendental). The gain is built once per sample and
//!   multiplied plane by plane (`mul_field_threads`). Peak memory: `B H W` floats of gain (`B C H
//!   W` with a `vessel_map`). No SIMD variant: the disc test and the gain are a few float32
//!   operations per pixel and the multiply is bandwidth bound; the compiler's autovectorisation
//!   of the plane loop is all it gets.
//!
//! Draw `rand`: eleven uniforms per sample (`per_sample_rand(B, 11)`: `n`, three `(cy, cx, r)`
//! slots, `φ0`); natively the call's stream, so the vessels and phase do not depend on θ (the
//! ghost field is linear in θ, the voids' gain monotone). `tr_ms`, `t_card_ms`, `te_ms` must be
//! finite and > 0. θ <= 0 returns `x`, as the owners do.

use std::borrow::Cow;

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::core::refusal::{Class, Refusal};
use super::super::kernels::math::elementwise::{add_alpha, mul_field_threads, mul_real};
use super::draws::{Kind, Src};
use super::inputs::voxel_mm_or_none;
use super::kspace::{Mul, Per, through_kspace};
use super::op_read::retired_repr;
use super::timing::line_times;
use super::{Applied, C32, Ctx, Data, DataMut};

super::op::opts!(Complex FlowGhosts = "flow_ghosts" by flow_ghosts {
    tr_ms: (f64, Option<Meta>) = opt_with_raw(50.0),
    t_card_ms: (f64, Option<Meta>) = opt_with_raw(1000.0),
    max_depth: f64 = opt(0.8),
});
super::op::opts!(CoreGather FlowVoids = "flow_voids" by flow_voids {
    te_ms: (f64, Option<Meta>) = opt_with_raw(20.0),
    max_velocity_cm_s: f64 = opt(50.0),
});

pub(crate) fn positive(axis: &str, name: &str, given: &(f64, Option<Meta>)) -> Result<f64> {
    let (v, raw) = (given.0, &given.1);
    if v > 0.0 && v.is_finite() && !matches!(raw, Some(Meta::Bool(_))) {
        Ok(v)
    } else {
        let shown = match raw {
            Some(o @ Meta::Bool(_)) => retired_repr(o),
            _ => format!("{v:?}"),
        };
        let text = format!("{axis}: {name} must be a finite number > 0; got {shown}");
        Err(Refusal::owner(Class::Value, text).into())
    }
}

/// The owner's seeded disc map of one sample, `H W` zeros and ones.
pub(crate) fn discs(u: &[f32], h: usize, w: usize) -> Vec<f32> {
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

/// The `vessel_map` input broadcast to the call's `B C H W` (rank 4 as the input), if given.
pub(crate) fn given_vessels(ctx: &Ctx, axis: &str) -> Result<Option<Vec<f32>>> {
    match ctx.inputs.get("vessel_map") {
        Some(a) if a.shape.len() != 4 => Err(Error::Value(format!(
            "{axis}: vessel_map must be a tensor of rank 4 like the input; got rank {}",
            a.shape.len()
        ))),
        Some(a) => Ok(Some(a.broadcast(axis, ctx.shape)?)),
        None => Ok(None),
    }
}

/// Sample `s`'s vessel map `(V, period)`: element `k` of the sample's `C H W` reads
/// `V[k % period]`, unclamped (the given map's `C H W`, or the discs' `H W` from draws `u`).
fn vessels<'a>(
    given: &'a Option<Vec<f32>>,
    u: &[f32],
    s: usize,
    ctx: &Ctx,
) -> (Cow<'a, [f32]>, usize) {
    let [_, c, h, w] = ctx.shape;
    match given {
        Some(m) => (Cow::Borrowed(&m[s * c * h * w..][..c * h * w]), c * h * w),
        None => (Cow::Owned(discs(u, h, w)), h * w),
    }
}

/// D37 past its checks (`None` at θ <= 0): the draws, the line factor `a cos(2π (c + φ0))` per
/// sample (`B H`) and the given vessel map (`B C H W`).
pub(crate) type GhostSetup<'a> = (Src<'a>, Vec<f32>, Option<Vec<f32>>);

pub(crate) fn ghost_setup<'a>(o: &FlowGhosts, ctx: &Ctx<'a>) -> Result<Option<GhostSetup<'a>>> {
    let tr = positive("flow_ghosts", "tr_ms", &o.tr_ms)?;
    let tc = positive("flow_ghosts", "t_card_ms", &o.t_card_ms)?;
    let depth = o.max_depth;
    let [b, _, h, _] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, b, 11)?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    let times = line_times(h, tr * 1e-3);
    let m = ghost_lines(&times, tc, ctx.theta * depth, &u, b)?;
    let given = given_vessels(ctx, "flow_ghosts")?;
    Ok(Some((u, m, given)))
}

/// The line factors `a cos(2π (c + φ0))` of `b` samples at the line times (s), sample-major.
pub(crate) fn ghost_lines(
    times: &[f64],
    tc_ms: f64,
    a: f64,
    u: &Src,
    b: usize,
) -> Result<Vec<f32>> {
    let (a, two_pi) = (a as f32, std::f64::consts::TAU as f32);
    let cycles: Vec<f32> = times
        .iter()
        .map(|&t| ((t / (tc_ms * 1e-3)) % 1.0) as f32)
        .collect();
    let mut m = Vec::with_capacity(b * times.len());
    for s in 0..b {
        let phi = u.sample(s)?[10];
        m.extend(cycles.iter().map(|&cy| a * (two_pi * (cy + phi)).cos()));
    }
    Ok(m)
}

fn flow_ghosts(o: &FlowGhosts, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some((u, m, given)) = ghost_setup(o, ctx)? else {
        return Ok(Applied::Done);
    };
    let [b, c, h, w] = ctx.shape;
    let n = c * h * w;
    let mut g = vec![C32::new(0.0, 0.0); b * n];
    for s in 0..b {
        let us = u.sample(s)?;
        let (v, per) = vessels(&given, &us, s, ctx);
        for (k, (o, &z)) in g[s * n..][..n]
            .iter_mut()
            .zip(&buf[s * n..][..n])
            .enumerate()
        {
            *o = mul_real(z, v[k % per].clamp(0.0, 1.0));
        }
    }
    through_kspace(ctx, &mut g, Mul::Real(&m), Per::Line)?;
    for (z, &q) in buf.iter_mut().zip(&g) {
        *z = add_alpha(*z, q);
    }
    Ok(Applied::Computed)
}

/// D38 past its checks (`None` at θ <= 0): the draws and `f32(1 - f)`.
pub(crate) fn voids_setup<'a>(o: &FlowVoids, ctx: &Ctx<'a>) -> Result<Option<(Src<'a>, f32)>> {
    let te = positive("flow_voids", "te_ms", &o.te_ms)?;
    let vmax = o.max_velocity_cm_s;
    let thk = voxel_mm_or_none(ctx, "flow_voids")?.map_or(5.0, |v| v[0]);
    let u = ctx.draw("rand", Kind::Uniform, ctx.shape[0], 11)?;
    if ctx.theta <= 0.0 {
        return Ok(None);
    }
    Ok(Some((u, washed_out(ctx.theta * vmax, te, thk))))
}

/// `f32(1 - f)`, `f` the spin-echo washout of `v` cm/s over `te` ms in a slice of `thk` mm.
pub(crate) fn washed_out(v: f64, te: f64, thk: f64) -> f32 {
    let wash = 1.0 - v * 0.01 * (te / 2.0) / thk;
    (1.0 - if wash > 0.0 { wash } else { 0.0 }) as f32
}

fn flow_voids(o: &FlowVoids, ctx: &Ctx, x: Data, out: DataMut) -> Result<Applied> {
    let Some((u, keep)) = voids_setup(o, ctx)? else {
        return Ok(Applied::Identity);
    };
    let [b, _, h, w] = ctx.shape;
    let given = given_vessels(ctx, "flow_voids")?;
    // One gain plane per sample (`H W`, shared by the coils) or per `(sample, coil)` of a map.
    let mut gain = Vec::with_capacity(given.as_ref().map_or(b * h * w, Vec::len));
    for s in 0..b {
        let (v, _) = vessels(&given, &u.sample(s)?, s, ctx);
        gain.extend(v.iter().map(|&v| 1.0 - v.clamp(0.0, 1.0) * keep));
    }
    let n = h * w;
    match (x, out) {
        (Data::Complex(x), DataMut::Complex(o)) => {
            mul_field_threads(Some(x), &gain, n, o, ctx.threads)
        }
        (Data::Real(x), DataMut::Real(o)) => mul_field_threads(Some(x), &gain, n, o, ctx.threads),
        _ => unreachable!("dtypes checked by apply"),
    }?;
    Ok(Applied::Computed)
}
