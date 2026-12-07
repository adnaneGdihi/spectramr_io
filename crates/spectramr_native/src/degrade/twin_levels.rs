//! The twin levels only a plan sets (`twin_plan.rs`): what the config's `snr_range` and the voxel
//! size change in the twin's stages. Each reads the call's options and defaults to the twin's
//! value, so the `twin_native` binder (which never names them) is unchanged.
//!
//! Owner: `DigitalTwinSimulator.snr_range` and `max_translation` (`mm_to_pixels`).

use super::super::core::error::Result;
use super::Ctx;
use super::twin::SNR_DB;

/// Option names a plan may set beyond the twin's kwargs.
pub(super) const EXTRAS: [&str; 3] = ["snr_min", "snr_max", "motion_voxel_mm"];

/// `snr_range`, `(min, max)` dB.
pub(super) fn snr(ctx: &Ctx) -> Result<(f64, f64)> {
    Ok((ctx.opt("snr_min", SNR_DB.0)?, ctx.opt("snr_max", SNR_DB.1)?))
}

/// The mean in-plane voxel (mm) the motion's millimetres are read at; 1 without a stamp.
pub(super) fn voxel_mm(ctx: &Ctx) -> Result<f64> {
    ctx.opt("motion_voxel_mm", 1.0)
}
