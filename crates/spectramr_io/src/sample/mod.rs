//! The sample types of the data plane (SPEC-DATA-PLANE-001 §3): `Array`, `Image`, `Subject`,
//! the two volume layouts and the precision plan. Pure Rust, no Python types.
//!
//! Owners matched (goldens in `native/tests/goldens/`): `data/volumes/{image,subject,types,
//! encodings}.py`, `data/transforms/layout.py`, `data/precision.py`,
//! `data/collation/device_lift.py`.

pub mod args;
pub mod array;
pub mod cast;
pub mod cast_held;
pub mod cast_output;
pub mod concat;
pub mod geometry;
pub mod image;
pub mod itk_grid;
pub mod layout;
pub mod precision;
pub mod pyrepr;
pub mod repetition;
pub mod subject;

#[cfg(test)]
mod tests;

pub use array::{Array, PlaneElem};
pub use image::{Domain, Image, Kind};
pub use subject::{Entry, Meta, Subject};
