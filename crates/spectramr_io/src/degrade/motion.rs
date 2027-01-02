//! Translational motion on 2-D slices (family iii): the object moves by `d(ky)` px along readout
//! while phase-encode line `ky` is acquired, so centred k-space gains `exp(-2πi kx d(ky))`
//! ([`kspace::ramp`], one phase per readout sample of each line):
//!
//! - D29 `translation_drift` (`slice2d/motion.py`): `d = f32(θ max_drift_px) (2 ky / max(H - 1,
//!   1) - 1)`, a linear ramp.
//! - D30 `sudden_motion`: `d = f32(θ max_shift_px)` from line `H // 2` on, 0 before.
//! - D31 `random_motion`: `d = (2 u - 1) f32(θ max_shift_px)`, `u` one uniform per line shared by
//!   every sample (the owner's one `torch.rand(H)`). Draw `rand`, `H` values; natively the
//!   stream's first `H` uniforms, so `d` at θ is `d` at 1 times θ (nested).
//! - core `motion` (`core/metrics/meta_evaluation/simulator.py::degrade_motion`): a constant
//!   phase on `round(min(max(θ, 0), 1) H / 2)` lines (half-even), the first of a uniform
//!   permutation; line `j` of it gains `exp(i φ_j)`, `φ_j = ((u_j - 0.5) 2 π) θ` in float32, the
//!   factor `(cos, sin)` in float64 rounded to complex64 (the owner's `torch.tensor(1j φ)`). Draws
//!   `perm` (`H`) and `rand` (one per corrupted line); natively the stream's permutation and
//!   uniforms at counter `j`, so the corrupted set and each line's `u` are nested in θ. θ is not
//!   clamped for the phase, as the owner's.
//!
//! - D43 `mechanical_vibration` (`catalogue/hardware_gradient.py`): line `ky` (at `t = f32(ky TR)`)
//!   moves by `s = f32(f64(f32(θ max_amplitude_mm / v)) sin(2π f t + 2π u1))` px along the axis
//!   picked per sample (`pe` when `floor(2 u0) = 0`, else `ro`), `v` that axis's size from the
//!   required `voxel_mm` input (`None`: 1 mm), so k-space gains `exp(-2πi (f_pe s_pe + f_ro
//!   s_ro))`. Draw `rand`, two uniforms per sample (the owner's `per_sample_rand`); natively the
//!   call's stream, nested in θ. `axis` (`pe` | `ro`, absent: drawn) fixes the direction for every
//!   sample; `u0` is then drawn and ignored, so `u1` keeps its place. A caller must pass it in the
//!   options mapping: as a kwarg it collides with the axis-name argument of the loader's call.
//!
//! The phase is the owners' float32 product, `(f32(-2π) kx) d` (`-1j 2π` is a complex scalar
//! promoted to complex64). θ = 0 (and no corrupted line) returns the complexified `x` where the
//! owners round through the FFT pair. Equivalence given the owner's draws: `sin`/`cos` libm
//! (SLEEF in torch), the FFT pair, `FFT_RTOL`. Peak memory: in place, plus one complex factor per
//! `(line, kx)` (`H W`, or `B H W` for per-sample schedules) and the FFT's per-thread tiles.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::masks::rules::py_round;
use super::draws::Kind;
use super::inputs::voxel_mm;
use super::kplan::{Domain, Factors, KPlan, Phase};
use super::kspace::Per;
use super::lines::finite;
use super::op_read::retired_repr;
use super::undersample::permutation;
use super::{Applied, C32, Ctx};

super::op::numbers!(Complex TranslationDrift = "translation_drift" by translation_drift { max_drift_px = 10.0 });
super::op::numbers!(Complex Sudden = "sudden_motion" by sudden { max_shift_px = 12.0 });
super::op::numbers!(Complex Random = "random_motion" by random { max_shift_px = 3.0 });
super::op::opts!(Complex Vibration = "mechanical_vibration" by vibration {
    max_amplitude_mm: f64 = opt(1.0),
    frequency_hz: f64 = opt(20.0),
    tr_s: f64 = opt(0.010),
    axis: Option<Meta> = opt_raw(),
});

/// `true` for readout, `None` when the axis is drawn.
fn fixed_axis(given: &Option<Meta>) -> Result<Option<bool>> {
    match given {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::Str(s)) if s == "pe" => Ok(Some(false)),
        Some(Meta::Str(s)) if s == "ro" => Ok(Some(true)),
        Some(v) => Err(Error::Value(format!(
            "axis must be one of ('pe', 'ro') in slice_2d, got {}",
            retired_repr(v)
        ))),
    }
}

super::op::host!(super::kplan::run;
    translation_drift(TranslationDrift) = translation_drift_plan,
    sudden(Sudden) = sudden_plan,
    random(Random) = random_plan,
    core(CoreMotion) = core_plan,
    vibration(Vibration) = vibration_plan,
);

type Plan = Result<KPlan<'static>>;

pub(crate) fn translation_drift_plan(o: &TranslationDrift, ctx: &Ctx) -> Plan {
    let a = (ctx.theta * o.max_drift_px) as f32;
    if ctx.theta <= 0.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let h = ctx.shape[2];
    let den = h.saturating_sub(1).max(1) as f32;
    let d: Vec<f32> = (0..h).map(|ky| a * (2.0 * ky as f32 / den - 1.0)).collect();
    Ok(KPlan::Ramp(Phase::Shift(d)))
}

pub(crate) fn sudden_plan(o: &Sudden, ctx: &Ctx) -> Plan {
    let a = (ctx.theta * o.max_shift_px) as f32;
    if ctx.theta <= 0.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let h = ctx.shape[2];
    let d: Vec<f32> = (0..h).map(|ky| if ky >= h / 2 { a } else { 0.0 }).collect();
    Ok(KPlan::Ramp(Phase::Shift(d)))
}

pub(crate) fn random_plan(o: &Random, ctx: &Ctx) -> Plan {
    let a = (ctx.theta * o.max_shift_px) as f32;
    let h = ctx.shape[2];
    let u = ctx.draw("rand", Kind::Uniform, 1, h)?;
    if ctx.theta <= 0.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let mut d = vec![0f32; h];
    u.fill(0, &mut d)?;
    d.iter_mut().for_each(|v| *v = (*v * 2.0 - 1.0) * a);
    Ok(KPlan::Ramp(Phase::Shift(d)))
}

super::op::numbers!(Complex CoreMotion = "motion" by core {});

pub(crate) fn core_plan(_: &CoreMotion, ctx: &Ctx) -> Plan {
    let h = ctx.shape[2];
    // Python's min(max(θ, 0), 1) keeps a NaN θ (and then round raises).
    let frac = if ctx.theta.is_nan() {
        ctx.theta
    } else {
        ctx.theta.clamp(0.0, 1.0)
    } * 0.5;
    let n = py_round(finite(frac * h as f64)?).max(0) as usize;
    let perm = permutation(ctx, h)?;
    let u = ctx.draw("rand", Kind::Uniform, 1, n)?;
    if n == 0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let mut phi = vec![0f32; n];
    u.fill(0, &mut phi)?;
    let (pi, th) = (std::f64::consts::PI as f32, ctx.theta as f32);
    let mut m = vec![C32::new(1.0, 0.0); h];
    for (&line, &v) in perm.iter().zip(&phi) {
        let p = f64::from((v - 0.5) * 2.0 * pi * th);
        m[line] = C32::new(p.cos() as f32, p.sin() as f32);
    }
    Ok(KPlan::Mul(Factors::Complex(m), Per::Line, Domain::Always))
}

/// The owner's checks of D43's numbers.
pub(crate) fn vibration_checks(o: &Vibration) -> Result<()> {
    let (amp, freq, tr) = (o.max_amplitude_mm, o.frequency_hz, o.tr_s);
    if amp.is_nan() || amp < 0.0 || freq.is_nan() || freq < 0.0 || tr.is_nan() || tr <= 0.0 {
        return Err(Error::Value(format!(
            "need max_amplitude_mm >= 0, frequency_hz >= 0, tr_s > 0; got {amp:?}, {freq:?}, \
             {tr:?}"
        )));
    }
    Ok(())
}

pub(crate) fn vibration_plan(o: &Vibration, ctx: &Ctx) -> Plan {
    let (amp, freq, tr) = (o.max_amplitude_mm, o.frequency_hz, o.tr_s);
    vibration_checks(o)?;
    let fixed = fixed_axis(&o.axis)?;
    let [b, _, h, _] = ctx.shape;
    let u = ctx.draw("rand", Kind::Uniform, b, 2)?;
    let vox = voxel_mm(ctx, "mechanical_vibration")?;
    if ctx.theta <= 0.0 {
        return Ok(KPlan::Skip(Applied::Done));
    }
    let a_of = |i: usize| f64::from((ctx.theta * amp / vox[i]) as f32);
    let tau = std::f64::consts::TAU;
    // (pe, ro) shift of each (sample, line).
    let (mut pe, mut ro) = (Vec::with_capacity(b * h), Vec::with_capacity(b * h));
    for s in 0..b {
        let r = u.sample(s)?;
        let on_ro = fixed.unwrap_or((r[0] * 2.0).floor() >= 1.0);
        let a = a_of(if on_ro { 2 } else { 1 });
        let phase = tau * f64::from(r[1]);
        for ky in 0..h {
            let t = f64::from((ky as f64 * tr) as f32);
            let v = (a * (tau * freq * t + phase).sin()) as f32;
            let (p, q) = if on_ro { (0.0, v) } else { (v, 0.0) };
            pe.push(p);
            ro.push(q);
        }
    }
    Ok(KPlan::Ramp(Phase::PeRo(pe, ro)))
}
