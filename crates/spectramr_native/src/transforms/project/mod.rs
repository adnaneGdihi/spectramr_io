//! The project's transforms (`data/transforms/`) as Rust stages, one module per family, each a
//! composition of existing kernels (`coils/`, `kernels/`, `masks/`) over `sample::Subject`. A
//! stage writes what its owner writes: images, tensor entries (`Entry::Array`), the attribute
//! sync the owner's `update_attributes` or `add_image` performs, and the same error text.
//! Peak memory: each stage's own, stated in its module.

pub mod bookkeeping;
pub mod coils;
pub mod combine;
pub mod compress;
pub mod kspace_norm;
pub mod kspace_scale;
pub mod noise_gate;
pub mod normalize;
pub mod undersample;
pub mod whiten;

#[cfg(test)]
mod tests;
