//! The kind `m4raw_group` (`kinds::M4RAW_GROUP`): the four M4Raw members and what they share.
//!
//! - `repetitions`, `options`, `serve`, `stack`, `window`, `stores`, `skip`, `vendor`, `draw`:
//!   `M4RawRepetitionDataset`'s single-contrast route (family B; the repetition arithmetic is
//!   `kernels::repetition`, in head stages); `cross`: its cross-contrast route.
//! - `contrasts`: `M4RawTripletDataset`; `rep_contrasts`: `M4RawRepetitionTripletDataset`.
//! - `merged`: the reads of `load_kspace_volume` (family B; its NEX merge is the head stage
//!   `RepetitionAverage`).

pub mod contrasts;
pub mod cross;
pub mod draw;
pub mod merged;
pub mod options;
pub mod rep_contrasts;
pub mod repetitions;
pub mod serve;
pub mod skip;
pub mod stack;
pub mod stores;
pub mod vendor;
pub mod window;

#[cfg(test)]
mod tests_skip;
#[cfg(test)]
mod tests_vendor;
