//! The two failures `eg_run` reports, with the text every stage that eigendecomposes shares.
//!
//! A stage reports them at `base + code`: ESPIRiT as they are (`base` 0); whitening and
//! compression after their own basis checks (`SHIFT`, the `3 + bad` of their kernels).

pub const NONFINITE: i32 = 1;
pub const QL: i32 = 2;
pub const SHIFT: i32 = 3;

/// The host's text for status `code` of `stage`, whose eigendecomposition codes start at `base`.
pub fn message(code: i32, base: i32, stage: &str, file_id: &str) -> String {
    match code - base {
        NONFINITE => format!("{file_id}: eigh: the matrix holds a non-finite value"),
        QL => format!("{file_id}: eigh: QL iteration did not converge"),
        _ => format!("{file_id}: {stage} status {code}"),
    }
}
