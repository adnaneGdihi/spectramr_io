//! Manifest v1 (`manifest_version: "1"`): the dataset metadata, the file layout and one row per
//! addressable unit, written, read and scanned by the crate. Every other version is refused by
//! name. Host-only: a manifest is JSON and file metadata, so there is no CUDA path.
//!
//! `schema` + `vocab` describe the `dataset` and `layout` blocks and `check` enforces them;
//! `record` is a row; `model` reads and `write` writes the whole file; `validate` holds the
//! rules a typed manifest still breaks; `profile` is the table of dataset kinds and `scan` the
//! directory scanner they select; `load` is `load_index`.

mod check;
pub mod clock;
mod defaults;
pub mod digest;
pub mod load;
pub mod model;
pub mod profile;
pub mod record;
pub mod scan;
mod schema;
pub mod source;
mod strict;
mod validate;
mod vocab;
pub mod write;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_refusals;
#[cfg(test)]
mod tests_scan_refusals;
