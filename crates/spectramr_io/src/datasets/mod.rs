//! Dataset cores of the data plane (inventory section 9): each dataset's index, pairing and item
//! logic, beside the Python owners in `data/datasets/` (not wired). The Python owner of the split
//! hands in the records of one split; this layer never re-splits or re-orders them.
//!
//! - `index`, `codec`: the entries, their canonical bytes and digest.
//! - `item`: a `sample::Subject` plus the owner's aliases and key order.
//! - `family`: the `Family` trait (parse, derive, item); `sources`: the `sources!` table (name,
//!   constructor, option `Spec`, planned options) and `specs_*` the option specs it names;
//!   `kinds`: the kinds that serve several old sources (`volume`, `m4raw_group`); `retired`: the
//!   old source names, refused naming their kind and member;
//!   `steps`, `options`: the steps and the option reader the families share (`Options` over
//!   `sample::args::Args`); `planned`: the options each owner serves that its family does not yet;
//!   `heads`: the stages a row requires at the head of every item, as data (`plan::heads` runs them).
//! - `kspace_h5`, `held`, `spacing`: `UniversalMRIDataset` on `fastmri_h5` (family A), with
//!   `domain_mix` refusing a file list that mixes k-space and image-only files;
//!   `nifti_volume`: the same class on `nifti` (the `nifti` and `nifti_paired` routes);
//!   `nifti_shapes`: the image shapes of `OracleBssfpDataset` and `FMRIBoldSeriesDataset`.
//! - `m4raw_group`: the four M4Raw members (`M4RawRepetitionDataset`'s routes, the two triplet
//!   datasets and `load_kspace_volume`'s reads, family B);
//!   `read_layout`: the storage layout of the files an entry reads, for `plan::read_plan`.
//! - `burgers`, `darcy` (`pde_item`): `BurgersDataset`, `DarcyDataset` (family F, no file).
//! - `flow`: `FlowSyntheticDataset` (family F, no file); `synthetic`: the instantiator's
//!   in-memory smoke-test subjects (family F, no file). The generators' field and solve arithmetic
//!   is `kernels::synth`'s and the k-t mask `masks::kt`'s.
//! - `bart`: `BartKspaceDataset`'s Cartesian route on `core::cfl` (family G); `bart_radial`: its
//!   radial route, one `(file, slice, repetition)` block, its recon heads; `ismrmrd`:
//!   `IsmrmrdKspaceDataset`'s reads on `core::ismrmrd`, its recon a head (family G).
//! - `fmri_volume`, `cine`: `FMRIVolumeDataset` and `CineMRIDataset` (family D);
//!   `unpaired`: `UnpairedDomainDataset` (family C, a keyed B draw over row 5's read).
//!   `surface`: the flattening grid beside an fMRI volume; `suffix`: a file's format by its name.
//! - `slice_npy`, `png_pair`: `SliceDataset` and `PngPairedDataset` (family C).
//!
//! File decoding goes through the `core` readers with the entry's selection; nothing here
//! decodes a format.

pub mod bart;
pub mod bart_radial;
pub mod burgers;
pub mod cine;
pub mod clean_refs;
pub mod codec;
pub mod coil_maps;
pub mod darcy;
pub mod domain_mix;
pub mod family;
pub mod flow;
pub mod fmri_volume;
pub mod fov_crop;
pub mod heads;
pub mod held;
pub mod index;
pub mod ismrmrd;
pub mod ismrmrd_geometry;
pub mod item;
pub mod kinds;
pub mod kinds_volume;
pub mod kspace_h5;
pub mod m4raw_group;
pub mod meta_task;
pub mod nifti_shapes;
pub mod nifti_volume;
pub mod options;
pub mod pde_item;
pub mod planned;
pub mod png_pair;
pub mod preprocessed;
pub mod quantitative;
pub mod read_layout;
pub mod retired;
pub mod slice_npy;
pub mod sources;
pub mod sources_py;
pub mod spacing;
pub mod specs_files;
pub mod specs_m4raw;
pub mod specs_m4raw_heads;
pub mod specs_synth;
pub mod steps;
mod suffix;
mod surface;
pub mod synthetic;
pub mod trace;
pub mod universal_dicom;
pub mod universal_image;
pub mod unpaired;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bart;
#[cfg(test)]
mod tests_bart_fold;
#[cfg(test)]
mod tests_bart_heads;
#[cfg(test)]
mod tests_cine;
#[cfg(test)]
mod tests_files;
#[cfg(test)]
mod tests_flow;
#[cfg(test)]
mod tests_fmri_volume;
#[cfg(test)]
mod tests_heads;
#[cfg(test)]
mod tests_heads_faults;
#[cfg(test)]
mod tests_heads_member;
#[cfg(test)]
mod tests_ismrmrd;
#[cfg(test)]
mod tests_kinds;
#[cfg(test)]
mod tests_kinds_table;
#[cfg(test)]
mod tests_kinds_volume;
#[cfg(test)]
mod tests_nifti_volume;
#[cfg(test)]
mod tests_option_table;
#[cfg(test)]
mod tests_pde;
#[cfg(test)]
mod tests_preprocessed;
#[cfg(test)]
mod tests_quantitative;
#[cfg(test)]
mod tests_sources;
#[cfg(test)]
mod tests_steps;
#[cfg(test)]
mod tests_synthetic;
#[cfg(test)]
mod tests_universal_dicom;
#[cfg(test)]
mod tests_unpaired;
