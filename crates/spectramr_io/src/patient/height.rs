//! The height of a head: the brain is stretched along z about the reference slice, so that slice
//! is the same for every height.

use super::draw::{Draws, Rec, Record, put};
use super::values::CLIP;
use super::{Spec, refuse};
use crate::core::error::Result;

/// The block of a patient's draws that holds the height.
const HEIGHT: u64 = 1 << 21;
/// The largest coefficient of variation: at two deviations a head is then a fifth taller.
const MOST: f64 = 0.1;
/// The recorded positions and semi-axes, `(x, y, z)` in mm.
const POINTS: [&str; 4] = [
    "pial_semi_axes_mm",
    "head_semi_axes_mm",
    "centre_mm",
    "hippocampus_centre_mm",
];
/// The recorded volumes, and the one record of volumes by name.
const VOLUMES: [&str; 2] = ["lesion_volume_mm3", "hippocampus_mm3"];
const VOLUMES_BY_NAME: &str = "air_ml";

/// How many times taller than the reference the head of `spec` is; 1 unless it asks for a spread.
pub(super) fn drawn(spec: &Spec) -> Result<f64> {
    let Some(cv) = spec.head_height_cv else {
        return Ok(1.0);
    };
    if spec.anatomy != "brain" {
        return refuse(format!(
            "head_height_cv is a brain option; anatomy is '{}'",
            spec.anatomy
        ));
    }
    if !(0.0..=MOST).contains(&cv) {
        return refuse(format!("head_height_cv must be in [0, {MOST}], got {cv}"));
    }
    let z = Draws::own(spec.seed, HEIGHT).normal();
    Ok(1.0 + cv * z.clamp(-CLIP, CLIP))
}

/// Write the height, and stretch what `record` says along z.
pub(super) fn stretch(record: &mut Record, cv: f64, scale: f64) {
    points(record, scale);
    put(record, "head_height_cv", Rec::F(cv));
    put(record, "head_height_scale", Rec::F(scale));
}

/// What `record` says along z, `scale` times as tall.
pub(super) fn points(record: &mut Record, scale: f64) {
    for (key, value) in record {
        match value {
            Rec::L(v) if POINTS.contains(&key.as_str()) => {
                if let Some(Rec::F(z)) = v.get_mut(2) {
                    *z *= scale;
                }
            }
            Rec::L(v) => v.iter_mut().for_each(|one| {
                if let Rec::M(m) = one {
                    points(m, scale);
                }
            }),
            Rec::M(m) if key == VOLUMES_BY_NAME => m.iter_mut().for_each(|(_, one)| {
                if let Rec::F(volume) = one {
                    *volume *= scale;
                }
            }),
            Rec::M(m) => points(m, scale),
            Rec::F(volume) if VOLUMES.contains(&key.as_str()) => *volume *= scale,
            _ => {}
        }
    }
}
