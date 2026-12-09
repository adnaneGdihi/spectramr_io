//! D40 `b0_drift` (`catalogue/hardware_field.py::b0_drift_volume` through `run_as_volume`,
//! family iv) on a slice: a linear main-field drift `df = θ max_offset_hz τ` Hz.
//!
//! - `spin_warp` (default): `τ = t_ky / t_last` per line ([`line_times`] at TR 1, so `ky /
//!   (H - 1)`), and line `ky` moves `-df / bw_hz_per_px` px along readout
//!   ([`super::motion::shift_lines`], the readout line shift's one owner).
//! - `epi`: one shot per slice, `τ = 1`, so every line moves `-df H esp_s` px along PE (the
//!   owner's `shift_lines`, `exp(-2πi f_pe d)` per line); `esp_s` is required.
//!
//! The owner's checks (`bw_hz_per_px > 0`, `sequence`, `esp_s > 0`, EPI without `esp_s`,
//! `max_offset_hz >= 0`) in its order. No draws. θ <= 0 returns `x`. Equivalence: the shift in
//! float64 rounded to float32 as the owner's, the ramp libm against SLEEF, the FFT pair
//! `FFT_RTOL`. Peak memory: in place plus one `H W` complex factor table.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::inputs::voxel_mm;
use super::kspace::{Mul, Per, centred_freqs, ramp, through_kspace};
use super::motion::shift_lines;
use super::timing::line_times;
use super::{Applied, C32, Ctx};

// Parenthesised in the owner's order, no full stop: b0_geometric prints its own spelling.
const SEQUENCE: Names<bool> = Names::pairs(
    &[("spin_warp", false), ("epi", true)],
    "sequence must be one of {legal}, got {name:?}",
    List::Parens,
);

super::op::opts!(Complex B0Drift = "b0_drift" by b0_drift {
    max_offset_hz: f64 = opt(50.0),
    bw_hz_per_px: f64 = opt(250.0),
    sequence: String = opt_str("spin_warp"),
    esp_s: Option<f64> = opt_given(),
});

fn b0_drift(o: &B0Drift, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    // The owner takes the geometry's voxel size and does not read it; required as every voxel op.
    voxel_mm(ctx, "b0_drift")?;
    let bw = o.bw_hz_per_px;
    if bw.is_nan() || bw <= 0.0 {
        return Err(Error::Value(format!("bw_hz_per_px must be > 0, got {bw}")));
    }
    let epi = SEQUENCE.parse(&o.sequence)?;
    let esp = o.esp_s;
    if let Some(e) = esp.filter(|e| e.is_nan() || *e <= 0.0) {
        return Err(Error::Value(format!("esp_s must be > 0, got {e}")));
    }
    if epi && esp.is_none() {
        return Err(Error::Value(
            "an EPI B0 drift needs the echo spacing: set profile.esp_ms (or esp_s=)".into(),
        ));
    }
    let max = o.max_offset_hz;
    if max.is_nan() || max < 0.0 {
        return Err(Error::Value(format!(
            "max_offset_hz must be >= 0, got {max}"
        )));
    }
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let [_, _, h, _] = ctx.shape;
    let scale = ctx.theta * max;
    if let Some(esp) = esp.filter(|_| epi) {
        let tau = if h > 1 { 1.0 } else { 0.0 };
        let pe = (-(scale * tau) * (h as f64 * esp)) as f32;
        let (ky, cst) = (centred_freqs(h), (-std::f64::consts::TAU) as f32);
        let t = ramp(
            h,
            ctx.shape[3],
            |y, _| cst * (0.0 + ky[y] * pe),
            ctx.threads,
        )?;
        return through_kspace(ctx, buf, Mul::Complex(&t), Per::Point);
    }
    let t = line_times(h, 1.0);
    let last = t[h - 1].max(1e-30);
    let d: Vec<f32> = t
        .iter()
        .map(|&v| (-(scale * (v / last) / bw)) as f32)
        .collect();
    shift_lines(ctx, buf, &d)
}
