//! D33 `respiratory_motion` (`catalogue/motion_respiratory.py::respiratory_motion_volume` through
//! `run_as_volume`, family iii) on a slice: line `ky`, acquired at [`line_times`], sees the
//! breathing state `u` ([`breathing_state`], origin `t0` one uniform per call); relative to
//! `u_ref` (the lines' mean, or 0 for `reference="exhale"`) the object is scaled along AP by
//! `1 + s (u - u_ref)` about the FFT centre and shifted along SI by `A (u - u_ref)` px, with
//! `s = θ peak_ap_scale`, `A = θ peak_si_mm / voxel_mm[si]` (the required `voxel_mm` input,
//! [`voxel_mm`]; `None` is the owner's unit voxel).
//!
//! The scaling is rendered on the quantised levels `round_half_even(u (n_states - 1))` actually
//! used, each by [`warp_slab`] (zeros padding) and gathered per line by [`pose_lines_by`] (a level
//! equal to `u_ref` is the image itself, as the owner's `_render`); the shift is the per-line
//! phase `exp(-2πi f d)` ([`ramp`]) with `d` rounded to float32 from float64, as `line_phase`.
//! `si_axis`/`ap_axis` take `pe` or `ro` (distinct; `slice` needs a volume and raises).
//!
//! Draw `t0`: one float64 uniform per call (`torch.rand(1, dtype=float64)` on the call's CPU
//! generator); natively variate 0 of the stream's float64 uniforms. It does not depend on θ, so
//! the line-to-level map does not either and the shift is linear in θ. θ <= 0 returns `x`.
//! Equivalence given `t0`: the warp is bitwise given the levels; `u` is float64 libm against
//! torch's vectorised `cos`/`sin`/`exp` (a level could differ only at an exact half), the mean is
//! summed in order; the phase and FFT pair `FFT_RTOL`. Peak memory: [`pose_lines_by`]'s, one
//! grid (built per rendered level) and one complex `H W` phase table.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::grid_sample::Padding;
use super::draws::call_uniform_f64;
use super::inputs::voxel_mm;
use super::kspace::{Mul, Per, centred_freqs, cis, fftc, ramp, scale};
use super::op_read::retired_repr;
use super::slab::{slab_grid, warp_slab};
use super::timing::{Trace, breathing_state, line_times};
use super::warp::{Space, pose_lines_by};
use super::{Applied, C32, Ctx};

const AXIS: &str = "respiratory_motion";

super::op::opts!(Complex RespiratoryMotion = "respiratory_motion" by respiratory {
    si_axis: String = opt_name("pe"),
    ap_axis: String = opt_name("ro"),
    peak_si_mm: f64 = opt(20.0),
    peak_ap_scale: f64 = opt(0.04),
    trace: String = opt_str("breathing"),
    reference: String = opt_str("mean"),
    period_s: f64 = opt(4.0),
    tr_s: f64 = opt(0.5),
    n_states: std::result::Result<i64, super::super::core::meta::Meta> = opt_int(16),
});

#[derive(Clone, Copy)]
enum Axis {
    Pe,
    Ro,
    Slice,
}

const AXES: Names<Axis> = Names::pairs(
    &[("pe", Axis::Pe), ("ro", Axis::Ro), ("slice", Axis::Slice)],
    "must be one of {legal}; got {name:?}",
    List::Brackets,
);

const REFERENCES: Names<bool> = Names::pairs(
    &[("exhale", true), ("mean", false)],
    "reference must be one of {legal}; got {name:?}",
    List::Brackets,
);

/// `resolve_axes` on a slice: `true` when the axis is `pe`.
fn axis_is_pe(key: &str, value: &str) -> Result<bool> {
    match AXES.parse_after(&format!("{AXIS}: {key}"), value)? {
        Axis::Pe => Ok(true),
        Axis::Ro => Ok(false),
        Axis::Slice => Err(Error::Value(format!(
            "{AXIS}: {key}='slice' needs a volume; a 2-D slice has none"
        ))),
    }
}

/// Breathing levels above this are not distinguishable in the float64 trace (native-only bound).
const MAX_STATES: i64 = 1 << 52;

fn respiratory(o: &RespiratoryMotion, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (si_pe, ap_pe) = (
        axis_is_pe("si_axis", &o.si_axis)?,
        axis_is_pe("ap_axis", &o.ap_axis)?,
    );
    if si_pe == ap_pe {
        let a = if si_pe { "pe" } else { "ro" };
        return Err(Error::Value(format!(
            "{AXIS}: si_axis and ap_axis must be distinct; both {a:?}"
        )));
    }
    let trace = Trace::parse(AXIS, &o.trace)?;
    let exhale = REFERENCES.parse_after(&format!("{AXIS}:"), &o.reference)?;
    let (si_mm, ap_scale) = (o.peak_si_mm, o.peak_ap_scale);
    let (period, tr) = (o.period_s, o.tr_s);
    let bad = |what: &str, v: f64| Err(Error::Value(format!("{AXIS}: {what}; got {v}")));
    if si_mm.is_nan() || si_mm < 0.0 {
        return bad("peak_si_mm must be >= 0", si_mm);
    }
    if !(0.0..1.0).contains(&ap_scale) {
        return bad("peak_ap_scale must be in [0, 1)", ap_scale);
    }
    if period.is_nan() || period <= 0.0 {
        return bad("period_s must be > 0", period);
    }
    if tr.is_nan() || tr <= 0.0 {
        return bad("tr_s must be > 0", tr);
    }
    let states = match o.n_states.clone() {
        Ok(n) if n > MAX_STATES => {
            return Err(Error::Value(format!(
                "{AXIS}: n_states must be <= {MAX_STATES} (a level finer than float64 resolves); \
                 got {n}"
            )));
        }
        Ok(n) if n >= 2 => n as f64,
        Ok(n) => {
            return Err(Error::Value(format!(
                "{AXIS}: n_states must be an int >= 2; got {n}"
            )));
        }
        Err(v) => {
            let got = retired_repr(&v);
            return Err(Error::Value(format!(
                "{AXIS}: n_states must be an int >= 2; got {got}"
            )));
        }
    };
    let vox = voxel_mm(ctx, AXIS)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let [_, c, h, w] = ctx.shape;
    let t0 = call_uniform_f64(ctx.draws, ctx.stream, "t0", 0)?;
    let u = breathing_state(&line_times(h, tr), trace, period, t0);
    let u_ref = if exhale {
        0.0
    } else {
        u.iter().sum::<f64>() / h as f64
    };
    let shift_px = ctx.theta * si_mm / vox[if si_pe { 1 } else { 2 }];
    let s = ctx.theta * ap_scale;
    // A shift along phase-encode is one factor per line, so the readout FFT pair cancels.
    let space = if si_pe {
        Space::hybrid_if_finite(buf)
    } else {
        Space::KSpace
    };
    let axes = space.axes();
    if s > 0.0 {
        let top = states - 1.0;
        let level: Vec<usize> = u
            .iter()
            .map(|&v| (v * top).round_ties_even() as usize)
            .collect();
        let n = if ap_pe { h } else { w };
        // Each used level's grid is built when it is rendered, so one is alive at a time.
        pose_lines_by(ctx, buf, &level, space, |_, p, src, dst| {
            let lv = p as f64 / top - u_ref;
            if lv == 0.0 {
                return Ok(false);
            }
            let f = (1.0 / (1.0 + s * lv) - 1.0) as f32;
            let g = slab_grid(h, w, |i| {
                let at = if ap_pe { i / w } else { i % w };
                let d = (at as f32 - (n / 2) as f32) * f;
                if ap_pe { (d, 0.0) } else { (0.0, d) }
            });
            warp_slab(&g, [c, h, w], src, dst, Padding::Zeros, ctx.threads)?;
            Ok(true)
        })?;
    } else {
        fftc(buf, h, w, axes, Dir::Forward, ctx.threads)?;
    }
    if shift_px > 0.0 {
        let d: Vec<f32> = u.iter().map(|&v| ((v - u_ref) * shift_px) as f32).collect();
        let (ky, kx) = (centred_freqs(h), centred_freqs(w));
        let cst = (-std::f64::consts::TAU) as f32;
        if si_pe {
            let m: Vec<C32> = (0..h).map(|y| cis(cst * (0.0 + ky[y] * d[y]))).collect();
            scale(buf, ctx.shape, Mul::Complex(&m), Per::Line, ctx.threads)?;
            fftc(buf, h, w, axes, Dir::Inverse, ctx.threads)?;
            return Ok(Applied::Done);
        }
        let phase = ramp(
            h,
            w,
            |y, x| cst * ((0.0 + ky[y] * 0.0) + kx[x] * d[y]),
            ctx.threads,
        )?;
        scale(
            buf,
            ctx.shape,
            Mul::Complex(&phase),
            Per::Point,
            ctx.threads,
        )?;
    }
    fftc(buf, h, w, axes, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
