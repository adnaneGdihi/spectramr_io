//! The torchio-named stock operations of the data plane, composed from `kernels::math` (no new
//! numerics): `spatial` (crop, pad, flip on any element size) and `intensity` (z-normalisation,
//! gamma, additive noise, polynomial bias field on float32 / float64).
//!
//! Equivalence to `data/volumes/` per op, pinned by `native/tests/test_plane_*.py`:
//! - bitwise: crop, flip, pad (every implemented mode), noise addition, bias field multiply;
//! - allclose: z-normalisation (float64 accumulation, torch accumulates in float32), gamma
//!   (`powf` within 1 ulp of torch's SLEEF `pow`), the bias field itself (numpy's SIMD `exp`).
//!
//! Volumes are torchio's `(C, X, Y, Z)`; every entry point takes the 4-D shape explicitly.

pub mod intensity;
pub mod spatial;

#[cfg(test)]
mod tests;
