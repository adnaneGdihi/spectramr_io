//! Which k-space of an item a stage acquires from: the one rule of `PhysicsInformedMasking`,
//! `_KSpaceToInputTransform`, `DigitalTwinDegradation` and `AcquiredMeasurement`, on the host and
//! on a device batch (both ask it which keys they hold).
//!
//! A dataset whose input was measured apart from its reference serves that input as
//! `measured_kspace` (M4Raw: the input repetition; its `kspace` is the repetition average, the
//! target). Such an item is acquired from `measured_kspace`; every other from `kspace_raw`, else
//! `kspace`. Refused as ambiguous: `kspace_raw` beside `measured_kspace`, and a `measured_kspace`
//! that already has its `mask`.

use super::super::super::core::error::{Error, Result};

const RAW: &str = "kspace_raw";
const KSPACE: &str = "kspace";
pub(crate) const MEASURED: &str = "measured_kspace";
/// The mask's stamp of the key it masked, on the items that serve their own measurement.
pub const SOURCE_KEY: &str = "mask_source_key";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub key: &'static str,
    has_target: bool,
}

impl Source {
    /// Whether the item serves its measurement apart from the reference `kspace`.
    pub fn own(self) -> bool {
        self.key == MEASURED
    }

    /// Whether `stage` makes the absent `target` from this k-space. An item with its own
    /// measurement and no `target` (a repetition stack) has no reference to reconstruct.
    pub fn makes_target(self, stage: &str) -> Result<bool> {
        if self.own() && !self.has_target {
            return Err(Error::Value(format!(
                "{stage}: the item serves its measured input as '{MEASURED}' and no 'target'; the \
                 measurement is not its own reference. Serve a target, or leave the \
                 undersampling to the training strategy."
            )));
        }
        Ok(!self.has_target)
    }
}

/// The k-space `stage` acquires from, by the keys the item holds; `None` when it holds none.
pub fn acquired_source(stage: &str, has: impl Fn(&str) -> bool) -> Result<Option<Source>> {
    let own = has(MEASURED);
    for (other, why) in [
        (RAW, "both name the acquired k-space"),
        ("mask", "the measurement is already masked"),
    ] {
        if own && has(other) {
            return Err(Error::Value(format!(
                "{stage}: the item carries '{MEASURED}' and '{other}': {why}, so which k-space to \
                 acquire from is ambiguous."
            )));
        }
    }
    let key = [MEASURED, RAW, KSPACE].into_iter().find(|k| has(k));
    Ok(key.map(|key| Source {
        key,
        has_target: has("target"),
    }))
}
