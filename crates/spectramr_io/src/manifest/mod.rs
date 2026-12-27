//! Manifest v1 (`manifest_version: "1"`): the dataset metadata, the file layout and one row per
//! addressable unit, written, read and scanned by the crate. Every other version is refused by
//! name. Host-only: a manifest is JSON and file metadata, so there is no CUDA path.
//!
//! `schema` + `vocab` describe the `dataset` and `layout` blocks and `check` enforces them;
//! `record` is a row; `model` reads and `write` writes the whole file; `validate` holds the
//! rules a typed manifest still breaks; `pairing` joins input records to their targets; `profile` is
//! the table of dataset kinds, `scan_kind` how each reads a tree and `scan` the scanner; `load` is `load_index`.

pub mod build_all;
mod check;
pub mod clock;
mod defaults;
mod digest;
mod filter;
pub mod load;
pub mod model;
mod pairing;
pub mod profile;
pub mod record;
pub mod scan;
pub mod scan_kind;
mod schema;
pub mod source;
mod strict;
mod validate;
mod vocab;
mod write;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_dicom;
#[cfg(test)]
mod tests_extensions;
#[cfg(test)]
mod tests_filter;
#[cfg(test)]
mod tests_listed;
#[cfg(test)]
mod tests_manifest_keys;
#[cfg(test)]
mod tests_profiles;
#[cfg(test)]
mod tests_refusals;
#[cfg(test)]
mod tests_scan_contract;
#[cfg(test)]
mod tests_scan_refusals;
