//! Dataset cores of the data plane (inventory section 9): each dataset's index, pairing and item
//! logic, beside the Python owners in `data/datasets/` (not wired). The Python owner of the split
//! hands in the records of one split; this layer never re-splits or re-orders them.
//!
//! - `index`, `codec`: the entries, their canonical bytes and digest.
//! - `item`: a `sample::Subject` plus the owner's aliases and key order.
//! - `family`: the `Family` trait (parse, derive, item) and the name-to-constructor registry;
//!   `steps`, `options`: the steps and the option reader the families share; `planned`: the
//!   options each owner serves that its family does not yet.
//! - `kspace_h5`, `coil`, `coil_plan`, `held`, `spacing`: `UniversalMRIDataset` on `fastmri_h5` (family A);
//!   `nifti_volume`: the same class on `nifti` (the `nifti` and `nifti_paired` routes);
//!   `nifti_shapes`: the image shapes of `OracleBssfpDataset` and `FMRIBoldSeriesDataset`.
//! - `m4raw`, `m4raw_target`, `nex`: `M4RawRepetitionDataset`'s single-contrast route (family B).
//! - `slice_npy`, `png_pair`: `SliceDataset` and `PngPairedDataset` (family C);
//!   `kspace_volume`: the reads and NEX merge of `load_kspace_volume` (family B).
//!
//! File decoding goes through the `core` readers with the entry's selection; nothing here
//! decodes a format.

pub mod codec;
pub mod coil;
pub mod coil_maps;
pub mod coil_plan;
pub mod family;
pub mod held;
pub mod index;
pub mod item;
pub mod kspace_h5;
pub mod kspace_volume;
pub mod m4raw;
pub mod m4raw_draw;
pub mod m4raw_rep_triplet;
pub mod m4raw_stores;
pub mod m4raw_target;
pub mod m4raw_triplet;
pub mod nex;
pub mod nifti_shapes;
pub mod nifti_volume;
pub mod options;
pub mod planned;
pub mod png_pair;
pub mod slice_npy;
pub mod spacing;
pub mod steps;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_coil;
#[cfg(test)]
mod tests_coil_modes;
