//! The twin levels only a plan sets (`twin_plan.rs`): `snr_range`, the voxel size and the scanner
//! profile's field scale, dwell, shift, fat fraction and sequence. Each reads the call's options and
//! defaults to the unprofiled twin's value, so the `twin_native` binder (which never names them) is
//! unchanged. The plan builder resolves the profile's quantities from the owner's twin, so Rust
//! holds no second copy of their formulas.
//!
//! Owner: `DigitalTwinSimulator.snr_range`, `max_translation` (`mm_to_pixels`), `_b0_field_scale`,
//! `readout_dwell_s`, `chemical_shift_pixels`, `_b0_sequence` and `simulate_b1_bias_field(b0_T)`.

use super::super::core::error::Result;
use super::twin::SNR_DB;
use super::{Ctx, Opt};

/// Option names a plan may set beyond the twin's kwargs.
pub(super) const EXTRAS: [&str; 9] = [
    "snr_min",
    "snr_max",
    "motion_voxel_mm",
    "b0_field_scale",
    "b1_field_t",
    "readout_bw_hz_per_px",
    "chemical_shift_px",
    "fat_fraction",
    "b0_shift_sequence",
];

/// `snr_range`, `(min, max)` dB.
pub(super) fn snr(ctx: &Ctx) -> Result<(f64, f64)> {
    Ok((ctx.opt("snr_min", SNR_DB.0)?, ctx.opt("snr_max", SNR_DB.1)?))
}

/// The mean in-plane voxel (mm) the motion's millimetres are read at; 1 without a stamp.
pub(super) fn voxel_mm(ctx: &Ctx) -> Result<f64> {
    ctx.opt("motion_voxel_mm", 1.0)
}

/// The profile's `B0 / 3 T` on the off-resonance strengths; 1 without a profile.
pub(super) fn field_scale(ctx: &Ctx) -> Result<f64> {
    ctx.opt("b0_field_scale", 1.0)
}

/// B1's `(B0 / 3 T)^0.7` strength scale; 1 without a profile field.
pub(super) fn b1_scale(ctx: &Ctx) -> Result<f64> {
    Ok(match ctx.opt("b1_field_t", 0.0)? {
        t if t > 0.0 => (t / 3.0).powf(0.7),
        _ => 1.0,
    })
}

/// The ADC dwell of the distortion: the profile's `1 / (BW_px W)` at the call's readout length
/// (one plan serves every native size), else the twin's `b0_dwell_time`.
pub(super) fn dwell(ctx: &Ctx, own: f64) -> Result<f64> {
    Ok(match ctx.opt_given("readout_bw_hz_per_px")? {
        Some(bw) => 1.0 / (bw * ctx.shape[3] as f64),
        None => own,
    })
}

/// The fat-water shift in pixels: the profile's, else `own` (`chemical_shift_hz W dwell`).
pub(super) fn chemical_px(ctx: &Ctx, own: f64) -> Result<f64> {
    ctx.opt("chemical_shift_px", own)
}

/// The profile's fat fraction as the op's option; absent keeps the primitive's own default.
pub(super) fn fat_fraction(ctx: &Ctx) -> Result<Vec<(String, Opt)>> {
    Ok(ctx
        .opt_given("fat_fraction")?
        .map(|v| ("fat_fraction".to_owned(), Opt::Num(v)))
        .into_iter()
        .collect())
}

/// The distortion's shift model, `epi` or `spin_warp` (the op raises on any other).
pub(super) fn sequence(ctx: &Ctx) -> Result<Opt> {
    Ok(Opt::Str(
        ctx.opt_str("b0_shift_sequence", "epi")?.to_owned(),
    ))
}
