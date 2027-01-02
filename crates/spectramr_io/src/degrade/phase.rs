//! Phase and mirror artefacts on 2-D slices (families ii and iii):
//!
//! - D26 `stimulated_echo` (`slice2d/kspace_phase.py`): k-space times `1 + a exp(-2πi ky s)`,
//!   `a = θ max_amp`, `s = f32(θ max_shift_px) (0.7 + 0.3 u)` px along phase encode, `u` one
//!   uniform per call (draw `rand`). The owner adds `a k e` to `k`; here one factor per line, an
//!   ulp of `k` apart.
//! - D25 `iq_ghost` (same file), in the image: `y = x + g conj(x)` mirrored about the centre
//!   (`flip` then `roll` by `1 - n % 2` on both axes), then `d p` added to the real part of the
//!   centre pixel `(H // 2, W // 2)` of every coil, `p` the sample's peak `|y|`; `g`, `d` are
//!   `θ max (1 + 0.1 (u - 0.5))` for two uniforms per call (draw `rand`). No θ shortcut: the
//!   owner's θ = 0 output is `x + 0 · mirror`, so a non-finite mirror entry spreads as there.
//! - D23 `concomitant_phase` (`digital_twin/kspace_phase.py::simulate_concomitant_phase`), in the
//!   image: times `exp(i c r^2)`, `r^2 = x^2 + y^2` on torch's float32 `linspace` over the FOV
//!   (`n voxel_size_mm` mm), `c = γ G^2 τ / (8 B0)` with `G = θ max_gradient_mT_per_m`. No draws.
//! - D14 `eddy` (`slice2d/kspace_phase.py::_delegate_eddy` → `simulate_eddy_current`): k-space
//!   line `u = 2 f` times `exp(iπ (α u + β u^2))`, `α = n0 s`, `β = n1 s / 2` for two normals per
//!   sample (draw `randn`, the owner's `per_sample_randn` on the global generator under
//!   `rng_scope`; natively the call's stream, nested in θ), `s = θ linear_phase_scale` or the
//!   `strength` override.
//!
//! - D41 `gradient_delay` (`catalogue/hardware_field.py`), in hybrid `(ky, x)` space (the centred
//!   FFT along phase encode only): times `exp(-iπ τ s x / W)`, `τ = θ max_delay_dwell`, `s = -1`
//!   on even and `+1` on odd lines, `x` centred at `W // 2`. No draws. The 2-D kernel's
//!   `voxel_mm` (a tuple, unused by this op) is not offered.
//!
//! Phases are the owners' float32 expressions, `sin`/`cos` libm (SLEEF in torch). Where the
//! factor is exactly one the k-space ops return the complexified `x` (the owners round through
//! the FFT pair). Equivalence given the owner's draws: `FFT_RTOL` (the image-domain ops have no
//! FFT and agree to an ulp or two of the peak). Peak memory: in place, plus one factor per line
//! (per pixel for D23) and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::math::elementwise::{add_alpha, mul_real};
use super::super::kernels::select::min_max_by_threads;
use super::draws::Kind;
use super::grid::unit_axis;
use super::inputs::voxel_mm;
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::{
    Mul, Per, Steps, abs, centred_freqs, cis, in_kspace, planes, ramp, scale, scale_plane,
};
use super::op_read::endpoint_override;
use super::{Applied, C32, Ctx};

const TWO_PI: f32 = std::f64::consts::TAU as f32;

super::op::numbers!(Complex StimulatedEcho = "stimulated_echo" by stimulated_echo { max_amp = 0.4, max_shift_px = 6.0 });
super::op::numbers!(Complex IqGhost = "iq_ghost" by iq_ghost { max_dc_offset = 0.2, max_iq_imbalance = 0.35 });
super::op::numbers!(Complex Concomitant = "concomitant_phase" by concomitant {
    b0_T = 0.3,
    max_gradient_mT_per_m = 30.0,
    voxel_size_mm = 1.0,
    duration_ms = 5.0,
});
super::op::numbers!(Complex GradientDelay = "gradient_delay" by gradient_delay { max_delay_dwell = 0.5 });
super::op::opts!(Complex Eddy = "eddy" by eddy {
    linear_phase_scale: f64 = opt(5.0),
    strength: Option<f64> = opt_given(),
});

super::op::host!(super::kplan::run;
    stimulated_echo(StimulatedEcho) = stimulated_echo_plan,
    eddy(Eddy) = eddy_plan,
);

pub(crate) fn stimulated_echo_plan(o: &StimulatedEcho, ctx: &Ctx) -> Result<KPlan<'static>> {
    let (amp, shift) = (o.max_amp, o.max_shift_px);
    let u = ctx.draw("rand", Kind::Uniform, 1, 1)?;
    let a = (ctx.theta * amp) as f32;
    if a == 0.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let mut r = [0f32];
    u.fill(0, &mut r)?;
    let s = (ctx.theta * shift) as f32 * (0.7 + 0.3 * r[0]);
    let m: Vec<C32> = centred_freqs(ctx.shape[2])
        .iter()
        .map(|&ky| C32::new(1.0, 0.0) + mul_real(cis(-TWO_PI * ky * s), a))
        .collect();
    Ok(KPlan::Mul(Factors::Complex(m), Per::Line, Domain::Always))
}

/// D25's `(dc, iq)` gains from the call's two uniforms.
pub(crate) fn iq_gains(o: &IqGhost, ctx: &Ctx) -> Result<(f32, f32)> {
    let (dc_max, iq_max) = (o.max_dc_offset, o.max_iq_imbalance);
    let u = ctx.draw("rand", Kind::Uniform, 1, 2)?;
    let mut r = [0f32; 2];
    u.fill(0, &mut r)?;
    let dc = (dc_max * ctx.theta) as f32 * (1.0 + 0.1 * (r[0] - 0.5));
    let iq = (iq_max * ctx.theta) as f32 * (1.0 + 0.1 * (r[1] - 0.5));
    Ok((dc, iq))
}

/// Sample `i` of the conjugate mirror reads `(n - 1 - ((i - s) mod n))`, `s = 1 - n % 2`
/// (flip, then roll).
pub(crate) fn mirrored(n: usize) -> Vec<usize> {
    let s = 1 - n % 2;
    (0..n).map(|i| (n + s - 1 - i) % n).collect()
}

/// `dc` times the sample's peak `|y|` added at `centre` of every `plane`-long block. torch adds
/// the real `dc p` as `(dc p, 0)` through `add_alpha`: an infinite peak makes the imaginary part
/// NaN, and a -0.0 imaginary part becomes +0.0.
pub(crate) fn add_dc_spike(
    sample: &mut [C32],
    threads: usize,
    dc: f32,
    (plane, centre): (usize, usize),
    key: fn(C32) -> f32,
) {
    let peak = match min_max_by_threads(sample, threads, key) {
        Some((_, z)) if key(z).is_nan() => f32::NAN,
        Some((_, z)) => key(z),
        None => 0.0,
    };
    let add = C32::new(dc * peak, 0.0);
    for block in sample.chunks_exact_mut(plane) {
        block[centre] = add_alpha(block[centre], add);
    }
}

fn iq_ghost(o: &IqGhost, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (dc, iq) = iq_gains(o, ctx)?;
    let [_, c, h, w] = ctx.shape;
    let (my, mx) = (mirrored(h), mirrored(w));
    planes(ctx, buf, &[], None, Steps::Image, |_, plane, tmp| {
        tmp.c.clear();
        tmp.c.extend_from_slice(plane);
        let src = &tmp.c;
        for (i, z) in plane.iter_mut().enumerate() {
            *z = add_alpha(src[i], mul_real(src[my[i / w] * w + mx[i % w]].conj(), iq));
        }
        Ok(())
    })?;
    for sample in buf.chunks_exact_mut((c * h * w).max(1)) {
        let centre = (h / 2) * w + w / 2;
        add_dc_spike(sample, ctx.threads, dc, (h * w, centre), abs);
    }
    Ok(Applied::Computed)
}

/// D23's `y` and `x` axes (mm grid in m) and `c`.
pub(crate) fn concomitant_setup(o: &Concomitant, ctx: &Ctx) -> Result<(Vec<f32>, Vec<f32>, f32)> {
    let b0 = o.b0_T;
    let g = ctx.theta * o.max_gradient_mT_per_m;
    let (voxel, dur) = (o.voxel_size_mm, o.duration_ms);
    if b0 <= 0.0 || b0.is_nan() {
        return Err(Error::Value(format!("b0_T must be > 0; got {b0:?}.")));
    }
    let [_, _, h, w] = ctx.shape;
    let axis = |n: usize| {
        let fov = n as f64 * voxel * 1e-3;
        linspace_f32((-fov / 2.0) as f32, (fov / 2.0) as f32, n)
    };
    let gamma = std::f64::consts::TAU * super::chemical::GAMMA_BAR;
    let gt = g * 1e-3;
    let coef = ((gamma * gt.powi(2) * (dur * 1e-3)) / (8.0 * b0)) as f32;
    Ok((axis(h), axis(w), coef))
}

fn concomitant(o: &Concomitant, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (y, x, coef) = concomitant_setup(o, ctx)?;
    let [_, _, h, w] = ctx.shape;
    let m = ramp(h, w, |r, q| coef * (x[q] * x[q] + y[r] * y[r]), ctx.threads)?;
    scale(buf, ctx.shape, Mul::Complex(&m), Per::Point, ctx.threads)?;
    Ok(Applied::Computed)
}

pub(crate) fn eddy_plan(o: &Eddy, ctx: &Ctx) -> Result<KPlan<'static>> {
    let (over, endpoint) = (
        ("strength", o.strength),
        ("linear_phase_scale", o.linear_phase_scale),
    );
    let (given, lps) = endpoint_override("eddy", over, endpoint, 5.0)?;
    let [b, _, h, _] = ctx.shape;
    let n = ctx.draw("randn", Kind::Normal, b, 2)?;
    let s = given.unwrap_or(ctx.theta * lps) as f32;
    if s == 0.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let u = unit_axis(h);
    let pi = std::f32::consts::PI;
    let mut m = Vec::with_capacity(b * h);
    for k in 0..b {
        let ab = n.sample(k)?;
        let (alpha, beta) = (ab[0] * s, ab[1] * s * 0.5);
        m.extend(u.iter().map(|&v| cis(pi * (alpha * v + beta * (v * v)))));
    }
    Ok(KPlan::Mul(Factors::Complex(m), Per::Line, Domain::Always))
}

/// [`delay_ramp`] of a slice call.
pub(crate) fn gradient_delay_c(o: &GradientDelay, ctx: &Ctx) -> Result<Option<f32>> {
    // The owner takes the geometry's voxel size and does not read it; required as every voxel op.
    voxel_mm(ctx, "gradient_delay")?;
    delay_ramp(o, ctx.theta)
}

/// The ramp constant `f32(-π θ max_delay_dwell)` of [`gradient_delay`]; `None` at θ <= 0.
pub(crate) fn delay_ramp(o: &GradientDelay, theta: f64) -> Result<Option<f32>> {
    let max = o.max_delay_dwell;
    if max.is_nan() || max < 0.0 {
        return Err(Error::Value(format!(
            "max_delay_dwell must be >= 0, got {max:?}"
        )));
    }
    Ok((theta > 0.0).then(|| (-std::f64::consts::PI * (theta * max)) as f32))
}

/// `gradient_delay`: [`delay_lines`] after the checks.
fn gradient_delay(o: &GradientDelay, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let Some(c) = gradient_delay_c(o, ctx)? else {
        return Ok(Applied::Done);
    };
    delay_lines(c, ctx, buf)?;
    Ok(Applied::Computed)
}

/// The hybrid `(ky, x)` space times `exp(i c s (x - W/2) / W)`, `s = ±1` by `ky`'s parity.
pub(crate) fn delay_lines(c: f32, ctx: &Ctx, buf: &mut [C32]) -> Result<()> {
    let [_, _, h, w] = ctx.shape;
    let (wf, half) = (w as f32, (w / 2) as f32);
    let t = ramp(
        h,
        w,
        |ky, x| {
            let s = if ky % 2 == 1 { 1.0 } else { -1.0 };
            c * s * (x as f32 - half) / wf
        },
        ctx.threads,
    )?;
    in_kspace(ctx, buf, &[1], None, |p, plane, _| {
        scale_plane(ctx, plane, p, Mul::Complex(&t), Per::Point);
        Ok(())
    })
}
