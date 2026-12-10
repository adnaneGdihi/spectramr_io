//! The twin's levels ([`Levels`]): its kwargs (`twin_kwargs::LEVELS`, the tissue class) and the ones
//! only a plan sets (`twin_plan.rs`): `snr_range`, the voxel size and the scanner profile's field
//! scale, dwell, shift, fat fraction and sequence. Each defaults to the unprofiled twin's value, so
//! the `twin_native` binder (which never names the plan-only ones) is unchanged. The plan builder
//! resolves the profile's quantities from the owner's twin, so Rust holds no second copy of their
//! formulas.
//!
//! Every level is read once, when the call binds (`twin_kwargs::SPEC`); a read's refusal is kept
//! for the stage that uses the level, so a level no stage of the call reads is not refused, as
//! the twin reads only its enabled stages' levels.
//!
//! Owner: `DigitalTwinSimulator.snr_range`, `max_translation` (`mm_to_pixels`), `_b0_field_scale`,
//! `readout_dwell_s`, `chemical_shift_pixels`, `_b0_sequence` and `simulate_b1_bias_field(b0_T)`.

use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
use super::op::Args;
use super::twin::{SNR_DB, TISSUE_CLASS};
use super::twin_kwargs::{LEVELS, unread};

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

/// A level as read, or the refusal its stage raises.
type Kept<T> = std::result::Result<T, Refusal>;

fn kept<T: Clone>(v: &Kept<T>) -> Result<T> {
    v.clone().map_err(Into::into)
}

/// One call's twin levels, read at bind.
pub(super) struct Levels {
    /// [`LEVELS`], in its order.
    levels: Vec<Kept<f64>>,
    tissue_class: Kept<String>,
    snr: (Kept<f64>, Kept<f64>),
    voxel_mm: Kept<f64>,
    field_scale: Kept<f64>,
    b1_field_t: Kept<f64>,
    readout_bw: Kept<Option<f64>>,
    chemical_px: Kept<Option<f64>>,
    fat_fraction: Kept<Option<f64>>,
    sequence: Kept<String>,
}

impl Levels {
    /// Reads every declared name once; the kwargs no stage reads are read for their names alone
    /// (`twin_kwargs::check_opts` has checked their values).
    pub(super) fn read(a: &Args<'_>) -> Kept<Self> {
        let lv = Levels {
            levels: LEVELS.iter().map(|&(k, d)| a.opt(k, d)).collect(),
            snr: (a.opt("snr_min", SNR_DB.0), a.opt("snr_max", SNR_DB.1)),
            voxel_mm: a.opt("motion_voxel_mm", 1.0),
            field_scale: a.opt("b0_field_scale", 1.0),
            b1_field_t: a.opt("b1_field_t", 0.0),
            readout_bw: a.opt_given("readout_bw_hz_per_px"),
            chemical_px: a.opt_given("chemical_shift_px"),
            fat_fraction: a.opt_given("fat_fraction"),
            sequence: a.opt_str("b0_shift_sequence", "epi").map(str::to_owned),
            tissue_class: a
                .opt_str("magic_angle_tissue_class", TISSUE_CLASS)
                .map(str::to_owned),
        };
        for k in unread() {
            a.optional(k)?;
        }
        Ok(lv)
    }

    /// The twin kwarg `name` of [`LEVELS`].
    pub(super) fn level(&self, name: &str) -> Result<f64> {
        let i = LEVELS.iter().position(|(k, _)| *k == name);
        kept(
            i.and_then(|i| self.levels.get(i))
                .ok_or_else(|| Error::Value(format!("the twin has no level {name:?}")))?,
        )
    }

    pub(super) fn tissue_class(&self) -> Result<String> {
        kept(&self.tissue_class)
    }

    /// `snr_range`, `(min, max)` dB.
    pub(super) fn snr(&self) -> Result<(f64, f64)> {
        Ok((kept(&self.snr.0)?, kept(&self.snr.1)?))
    }

    /// The mean in-plane voxel (mm) the motion's millimetres are read at; 1 without a stamp.
    pub(super) fn voxel_mm(&self) -> Result<f64> {
        kept(&self.voxel_mm)
    }

    /// The profile's `B0 / 3 T` on the off-resonance strengths; 1 without a profile.
    pub(super) fn field_scale(&self) -> Result<f64> {
        kept(&self.field_scale)
    }

    /// B1's `(B0 / 3 T)^0.7` strength scale; 1 without a profile field.
    pub(super) fn b1_scale(&self) -> Result<f64> {
        Ok(match kept(&self.b1_field_t)? {
            t if t > 0.0 => (t / 3.0).powf(0.7),
            _ => 1.0,
        })
    }

    /// The ADC dwell of the distortion: the profile's `1 / (BW_px W)` at the call's readout length
    /// `w` (one plan serves every native size), else the twin's `b0_dwell_time` (`own`).
    pub(super) fn dwell(&self, w: usize, own: f64) -> Result<f64> {
        Ok(match kept(&self.readout_bw)? {
            Some(bw) => 1.0 / (bw * w as f64),
            None => own,
        })
    }

    /// The fat-water shift in pixels: the profile's, else `own` (`chemical_shift_hz W dwell`).
    pub(super) fn chemical_px(&self, own: f64) -> Result<f64> {
        Ok(kept(&self.chemical_px)?.unwrap_or(own))
    }

    /// The profile's fat fraction; absent keeps the primitive's own default.
    pub(super) fn fat_fraction(&self) -> Result<Option<f64>> {
        kept(&self.fat_fraction)
    }

    /// The distortion's shift model, `epi` or `spin_warp` (the op raises on any other).
    pub(super) fn sequence(&self) -> Result<String> {
        kept(&self.sequence)
    }
}
