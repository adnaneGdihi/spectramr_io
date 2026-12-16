//! The torchio-named stock operations of the data plane, composed from the kernels: `spatial`
//! (crop, pad, flip on any element size), `intensity` (z-normalisation, gamma, additive noise,
//! polynomial bias field), `warp` (Resample, Affine, ElasticDeformation plans for
//! `kernels::interp`, with `pad_value` for Affine's border rules), `rescale` (RescaleIntensity)
//! and `kspace` (Ghosting, Spike over `kernels::fft`).
//!
//! Equivalence to `data/volumes/` per op, pinned by `tests/unit/data/plane/`:
//! - bitwise: crop, flip, pad (every implemented mode), noise addition, bias field multiply,
//!   rescale, and every float32 or integer resample/affine/elastic on an axis-aligned grid;
//! - allclose: z-normalisation (float64 accumulation, torch accumulates in float32), gamma
//!   (`powf` within 1 ulp of torch's SLEEF `pow`), the bias field itself (numpy's SIMD `exp`),
//!   float64 affine (the chain is composed in float64, ITK chains vnl inverses), ghosting and
//!   spike (rustfft against pocketfft).
//!
//! Volumes are torchio's `(C, X, Y, Z)`; every entry point takes the 4-D shape explicitly.

pub mod census;
pub mod device;
pub mod fill;
pub mod intensity;
pub mod kspace;
pub mod pad_value;
pub mod project;
pub mod promote;
pub mod rescale;
pub mod spatial;
pub mod stage;
pub mod stage_kinds;
pub mod warp;

#[cfg(test)]
mod testkit;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bias_field;
#[cfg(test)]
mod tests_call_values;
